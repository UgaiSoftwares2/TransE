package com.fujitsu.labs.transe

import java.util.SplittableRandom
import java.util.concurrent.Callable
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Fast-TransX-style L1 margin training with shared, single-precision embeddings
 * and binary-search sampling from the complement of known positive triples.
 * Reference: https://github.com/thunlp/Fast-TransX/blob/master/transE/transE.cpp
 */
internal class FastTransETrainer(
    private val entityCount: Int,
    private val relationCount: Int,
    triples: List<TrainingTriple>,
    private val dimension: Int,
    rate: Double,
    margin: Double,
    bernoulli: Boolean,
) {
    internal data class TrainingTriple(val head: Int, val relation: Int, val tail: Int)

    private val step = rate.toFloat()
    private val margin = margin.toFloat()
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

    private var entities = FloatArray(0)
    private var translations = FloatArray(0)

    init {
        require(dimension > 0) { "Embedding dimension must be positive" }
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
        val bound = 6.0 / sqrt(dimension.toDouble())
        fun draw(): Float {
            var value: Double
            do {
                value = random.nextGaussian() / dimension
            } while (abs(value) > bound)
            return value.toFloat()
        }
        entities = FloatArray(Math.multiplyExact(entityCount, dimension)) { draw() }
        translations = FloatArray(Math.multiplyExact(relationCount, dimension)) { draw() }
        for (entity in 0 until entityCount) normalize(entities, entity * dimension)
        if (heads.isEmpty() || epochs == 0) return

        val batchCount = minOf(batches, heads.size)
        val batchSize = heads.size / batchCount
        val remainder = heads.size % batchCount
        val workers = minOf(threads, batchSize + if (remainder > 0) 1 else 0)
        val randoms = Array(workers) { random.split() }
        val executor = if (workers > 1) Executors.newFixedThreadPool(workers) else null
        try {
            repeat(epochs) { epoch ->
                var loss = 0.0
                repeat(batchCount) { batch ->
                    val samples = batchSize + if (batch < remainder) 1 else 0
                    if (executor == null) {
                        loss += trainSamples(samples, randoms[0])
                    } else {
                        val active = minOf(samples, workers)
                        val jobs = List(active) { worker ->
                            val count = samples / active + if (worker < samples % active) 1 else 0
                            Callable { trainSamples(count, randoms[worker]) }
                        }
                        // The workers update the shared rows asynchronously, like Fast-TransX.
                        // Joining at each batch boundary gives a consistent epoch loss.
                        loss += executor.invokeAll(jobs).sumOf { it.get() }
                    }
                }
                onEpoch(epoch, loss)
            }
        } finally {
            executor?.shutdownNow()
        }
    }

    private fun trainSamples(samples: Int, random: SplittableRandom): Double {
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
            loss += update(heads[sample], relation, tails[sample], replacement, replaceTail)
        }
        return loss
    }

    internal fun update(head: Int, relation: Int, tail: Int, replacement: Int, replaceTail: Boolean): Double {
        val h = head * dimension
        val t = tail * dimension
        val r = relation * dimension
        val alternate = replacement * dimension
        val nh = if (replaceTail) h else alternate
        val nt = if (replaceTail) alternate else t

        var positive = 0.0f
        var negative = 0.0f
        for (i in 0 until dimension) {
            positive += abs(entities[t + i] - entities[h + i] - translations[r + i])
            negative += abs(entities[nt + i] - entities[nh + i] - translations[r + i])
        }
        val hinge = margin + positive - negative
        if (hinge > 0.0f) {
            for (i in 0 until dimension) {
                // Fast-TransX evaluates the negative sign after the positive update
                // to the same coordinate, including rows shared by both triples.
                val positiveStep = if (entities[t + i] - entities[h + i] - translations[r + i] > 0.0f) step else -step
                translations[r + i] += positiveStep
                entities[h + i] += positiveStep
                entities[t + i] -= positiveStep
                val negativeStep = if (entities[nt + i] - entities[nh + i] - translations[r + i] > 0.0f) step else -step
                translations[r + i] -= negativeStep
                entities[nh + i] -= negativeStep
                entities[nt + i] += negativeStep
            }
        }
        normalize(translations, r)
        normalize(entities, h)
        if (t != h) normalize(entities, t)
        if (alternate != h && alternate != t) normalize(entities, alternate)
        return hinge.coerceAtLeast(0.0f).toDouble()
    }

    private fun normalize(vectors: FloatArray, offset: Int) {
        var squared = 0.0f
        for (i in offset until offset + dimension) squared += vectors[i] * vectors[i]
        if (squared > 1.0f) {
            val scale = 1.0f / sqrt(squared)
            for (i in offset until offset + dimension) vectors[i] *= scale
        }
    }

    // Convert only after training; the public API and serialized models retain DoubleArray rows.
    fun entityVectors(): Array<DoubleArray> = rows(entities, entityCount)
    fun relationVectors(): Array<DoubleArray> = rows(translations, relationCount)

    private fun rows(vectors: FloatArray, count: Int): Array<DoubleArray> =
        Array(count) { row -> DoubleArray(dimension) { column -> vectors[row * dimension + column].toDouble() } }
}
