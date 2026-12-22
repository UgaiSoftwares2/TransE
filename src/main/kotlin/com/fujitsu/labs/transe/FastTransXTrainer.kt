package com.fujitsu.labs.transe

import java.util.SplittableRandom
import java.util.concurrent.Callable
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.sqrt

/** Shared negative index and bounded worker pool for the Fast-TransX models. */
internal abstract class FastTransXTrainer(
    protected val entityCount: Int,
    protected val relationCount: Int,
    triples: List<TrainingTriple>,
    protected val dimension: Int,
    protected val relationDimension: Int,
    rate: Double,
    margin: Double,
    bernoulli: Boolean,
) {
    internal data class TrainingTriple(val head: Int, val relation: Int, val tail: Int)

    protected val step = rate.toFloat()
    protected val margin = margin.toFloat()
    private val heads = IntArray(triples.size) { triples[it].head }
    private val tails = IntArray(triples.size) { triples[it].tail }
    private val relations = IntArray(triples.size) { triples[it].relation }
    private val blockedTails = NegativeIndex(triples, byHead = true, relationCount = relationCount)
    private val blockedHeads = NegativeIndex(triples, byHead = false, relationCount = relationCount)
    private val tailProbability =
        DoubleArray(relationCount) { relation ->
            val headCount = blockedTails.groupCounts[relation]
            val tailCount = blockedHeads.groupCounts[relation]
            if (!bernoulli || headCount + tailCount == 0) 0.5 else headCount.toDouble() / (headCount + tailCount)
        }

    protected var entities = FloatArray(0)
    protected var translations = FloatArray(0)

    init {
        require(dimension > 0 && relationDimension > 0) { "Embedding dimension must be positive" }
        require(step.isFinite() && step > 0.0f) { "Learning rate must be finite and positive" }
        require(this.margin.isFinite() && this.margin >= 0.0f) { "Margin must be finite and non-negative" }
    }

    internal class NegativeIndex(
        triples: List<TrainingTriple>,
        byHead: Boolean,
        relationCount: Int,
    ) {
        private val blocked = IntArray(triples.size)
        private val starts = IntArray(triples.size)
        private val ends = IntArray(triples.size)
        val groupCounts = IntArray(relationCount)

        init {
            // Sort once by fixed endpoint, relation and corrupted endpoint, then
            // cache the block boundaries for every training triple.
            val order =
                triples.indices.sortedWith(
                    compareBy<Int> { if (byHead) triples[it].head else triples[it].tail }
                        .thenBy { triples[it].relation }
                        .thenBy { if (byHead) triples[it].tail else triples[it].head },
                )
            var start = 0
            while (start < order.size) {
                val first = triples[order[start]]
                val endpoint = if (byHead) first.head else first.tail
                var end = start
                var uniqueEnd = start
                var previous = -1
                while (end < order.size) {
                    val triple = triples[order[end]]
                    val current = if (byHead) triple.head else triple.tail
                    if (current != endpoint || triple.relation != first.relation) break
                    val excluded = if (byHead) triple.tail else triple.head
                    if (excluded != previous) {
                        blocked[uniqueEnd++] = excluded
                        previous = excluded
                    }
                    end++
                }
                for (position in start until end) {
                    starts[order[position]] = start
                    ends[order[position]] = uniqueEnd
                }
                groupCounts[first.relation]++
                start = end
            }
        }

        fun available(sample: Int, entityCount: Int): Int = entityCount - (ends[sample] - starts[sample])

        // Map an integer rank among the available entities to its actual ID.
        // Subtracting each excluded ID's ordinal makes the search monotonic.
        fun entityAt(sample: Int, rank: Int): Int {
            val start = starts[sample]
            var low = start
            var high = ends[sample]
            while (low < high) {
                val middle = (low + high) ushr 1
                if (blocked[middle] - (middle - start) <= rank) {
                    low = middle + 1
                } else {
                    high = middle
                }
            }
            return rank + low - start
        }
    }

    fun run(
        epochs: Int,
        batches: Int,
        threads: Int,
        onEpoch: (Int, Double) -> Unit,
    ) {
        require(epochs >= 0 && batches > 0 && threads > 0) { "Invalid training iteration or thread count" }
        val random = SplittableRandom()
        initializeVectors(random)
        if (heads.isEmpty() || epochs == 0) return

        val batchCount = minOf(batches, heads.size)
        val batchSize = heads.size / batchCount
        val remainder = heads.size % batchCount
        val workers = minOf(threads, batchSize + if (remainder > 0) 1 else 0)
        val randoms = Array(workers) { random.split() }
        val scratch = Array(workers) { FloatArray(scratchSize) }
        val executor = if (workers > 1) Executors.newFixedThreadPool(workers) else null
        try {
            repeat(epochs) { epoch ->
                var loss = 0.0
                repeat(batchCount) { batch ->
                    val samples = batchSize + if (batch < remainder) 1 else 0
                    if (executor == null) {
                        loss += trainSamples(samples, randoms[0], scratch[0])
                    } else {
                        val active = minOf(samples, workers)
                        val jobs = List(active) { worker ->
                            val count = samples / active + if (worker < samples % active) 1 else 0
                            Callable { trainSamples(count, randoms[worker], scratch[worker]) }
                        }
                        // The workers update the shared rows asynchronously, like Fast-TransX.
                        // Joining at each batch boundary gives a consistent epoch loss.
                        loss += executor.invokeAll(jobs).sumOf { it.get() }
                    }
                    finishBatch()
                }
                onEpoch(epoch, loss)
            }
        } finally {
            executor?.shutdownNow()
        }
    }

    private fun trainSamples(samples: Int, random: SplittableRandom, scratch: FloatArray): Double {
        var loss = 0.0
        repeat(samples) {
            val sample = random.nextInt(heads.size)
            val relation = relations[sample]
            var replaceTail = random.nextDouble() < tailProbability[relation]
            var index = if (replaceTail) blockedTails else blockedHeads
            var available = index.available(sample, entityCount)
            if (available == 0) {
                replaceTail = !replaceTail
                index = if (replaceTail) blockedTails else blockedHeads
                available = index.available(sample, entityCount)
                if (available == 0) return@repeat
            }
            val replacement = index.entityAt(sample, random.nextInt(available))
            loss += update(heads[sample], relation, tails[sample], replacement, replaceTail, scratch)
        }
        return loss
    }


    protected open val scratchSize: Int = 0

    protected open fun initializeVectors(random: SplittableRandom) {
        entities = randomRows(entityCount, dimension, random)
        translations = randomRows(relationCount, relationDimension, random)
        for (entity in 0 until entityCount) normalize(entities, entity * dimension, dimension)
    }

    protected open fun finishBatch() {}

    internal abstract fun update(
        head: Int,
        relation: Int,
        tail: Int,
        replacement: Int,
        replaceTail: Boolean,
        scratch: FloatArray = FloatArray(0),
    ): Double

    protected fun randomRows(
        count: Int,
        width: Int,
        random: SplittableRandom,
        bound: Double = 6.0 / sqrt(width.toDouble()),
    ): FloatArray {
        return FloatArray(Math.multiplyExact(count, width)) {
            var value: Double
            do {
                value = random.nextGaussian() / width
            } while (abs(value) > bound)
            value.toFloat()
        }
    }

    protected fun normalize(vectors: FloatArray, offset: Int, width: Int, unit: Boolean = false) {
        var squared = 0.0f
        for (i in offset until offset + width) squared += vectors[i] * vectors[i]
        if (unit && squared == 0.0f) {
            vectors[offset] = 1.0f
        } else if (unit || squared > 1.0f) {
            val scale = 1.0f / sqrt(squared)
            for (i in offset until offset + width) vectors[i] *= scale
        }
    }

    // Public API and existing serialization retain DoubleArray rows.
    fun entityVectors(): Array<DoubleArray> = rows(entities, entityCount, dimension)
    fun relationVectors(): Array<DoubleArray> = rows(translations, relationCount, relationDimension)

    protected fun rows(vectors: FloatArray, count: Int, width: Int): Array<DoubleArray> =
        Array(count) { row -> DoubleArray(width) { column -> vectors[row * width + column].toDouble() } }
}
