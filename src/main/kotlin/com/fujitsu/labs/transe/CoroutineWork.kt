package com.fujitsu.labs.transe

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import java.util.SplittableRandom

/** Scores are written to disjoint array slots; ties use candidate order. */
internal class CandidateScores(
    private val names: List<String>,
    private val scores: DoubleArray,
) {
    private fun sortedIndices(include: (Double) -> Boolean): IntArray {
        var order = IntArray(scores.size)
        var count = 0
        for (i in scores.indices) if (include(scores[i])) order[count++] = i
        if (count == 0) return IntArray(0)

        // Stable merge sort over primitive candidate indices. Equal scores retain candidate order.
        var scratch = IntArray(count)
        var width = 1
        while (width < count) {
            var start = 0
            while (start < count) {
                val middle = start + minOf(width, count - start)
                val end = middle + minOf(width, count - middle)
                var left = start
                var right = middle
                var destination = start
                while (left < middle && right < end) {
                    if (scores[order[left]].compareTo(scores[order[right]]) <= 0) {
                        scratch[destination++] = order[left++]
                    } else {
                        scratch[destination++] = order[right++]
                    }
                }
                if (left < middle) order.copyInto(scratch, destination, left, middle)
                if (right < end) order.copyInto(scratch, destination, right, end)
                start = end
            }
            val previous = order
            order = scratch
            scratch = previous
            width = if (width > count / 2) count else width * 2
        }
        return if (order.size == count) order else order.copyOf(count)
    }

    fun ranked(include: (Double) -> Boolean = { true }): Map<String, Double> {
        val order = sortedIndices(include)
        val result = LinkedHashMap<String, Double>(order.size)
        for (index in order) result[names[index]] = scores[index]
        return result
    }

    /** For heavily repeated queries, sort once instead of scanning all candidates for each target. */
    fun ranks(targets: Set<String>): Map<String, Int> {
        val result = HashMap<String, Int>(targets.size)
        if (targets.size < 16) {
            for (target in targets) rank(target)?.let { result[target] = it }
        } else {
            val order = sortedIndices { true }
            for (i in order.indices) {
                val name = names[order[i]]
                if (name in targets) result[name] = i + 1
                if (result.size == targets.size) break
            }
        }
        return result
    }

    fun rank(target: String): Int? {
        val index = names.indexOf(target)
        if (index < 0) return null
        val value = scores[index]
        var rank = 1
        for (i in scores.indices) {
            val comparison = scores[i].compareTo(value)
            if (comparison < 0 || (comparison == 0 && i < index)) rank++
        }
        return rank
    }

    companion object {
        fun fromMap(map: Map<String, Double>) = CandidateScores(map.keys.toList(), map.values.toDoubleArray())
    }
}

internal fun scoreCandidates(
    ids: IntArray,
    names: List<String>,
    threads: Int,
    workPerCandidate: Int,
    score: (Int) -> Double,
): CandidateScores = scoreCandidatesWithWorker(ids, names, threads, workPerCandidate) { score }

/** Each scorer owns its temporary storage for the duration of this query. */
internal fun scoreCandidatesWithWorker(
    ids: IntArray,
    names: List<String>,
    threads: Int,
    workPerCandidate: Int,
    createScorer: () -> (Int) -> Double,
): CandidateScores {
    val scores = DoubleArray(ids.size)
    // Small vectors and short candidate lists are faster in a tight sequential loop.
    val workers = minOf(threads, ids.size, (ids.size.toLong() * workPerCandidate / 100_000).coerceIn(1, threads.toLong()).toInt())
    if (workers <= 1) {
        val score = createScorer()
        for (i in ids.indices) scores[i] = score(ids[i])
    } else {
        runBlocking {
            repeat(workers) { worker ->
                launch(Dispatchers.Default) {
                    val score = createScorer()
                    val start = (worker.toLong() * ids.size / workers).toInt()
                    val end = ((worker + 1L) * ids.size / workers).toInt()
                    for (i in start until end) scores[i] = score(ids[i])
                }
            }
        }
    }
    return CandidateScores(names, scores)
}

/** An immutable index maps a uniformly sampled rank to an entity not in the positive triples. */
internal class CoroutineTraining
    @JvmOverloads
    constructor(
        private val heads: IntArray,
        private val relations: IntArray,
        private val tails: IntArray,
        private val entityCount: Int,
        relationCount: Int,
        bernoulli: Boolean,
        threads: Int = 1,
    ) {
        private class NegativeIndex(
            fixed: IntArray,
            relations: IntArray,
            replaced: IntArray,
            entityCount: Int,
            relationCount: Int,
        ) {
            private val blocked = IntArray(fixed.size)
            private val starts = IntArray(fixed.size)
            private val ends = IntArray(fixed.size)
            val groups = IntArray(relationCount)

            init {
                // Three stable counting-sort passes order integer IDs lexicographically without boxing.
                var order = IntArray(fixed.size) { it }
                var scratch = IntArray(fixed.size)
                val counts = IntArray(maxOf(entityCount, relationCount))
                for (keys in arrayOf(replaced, relations, fixed)) {
                    counts.fill(0)
                    for (sample in order) counts[keys[sample]]++
                    var offset = 0
                    for (key in counts.indices) {
                        val frequency = counts[key]
                        counts[key] = offset
                        offset += frequency
                    }
                    for (sample in order) scratch[counts[keys[sample]]++] = sample
                    val previous = order
                    order = scratch
                    scratch = previous
                }
                var start = 0
                while (start < order.size) {
                    val first = order[start]
                    var end = start
                    var uniqueEnd = start
                    var previous = -1
                    while (end < order.size) {
                        val sample = order[end]
                        if (fixed[sample] != fixed[first] || relations[sample] != relations[first]) break
                        val excluded = replaced[sample]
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
                    groups[relations[first]]++
                    start = end
                }
            }

            fun available(
                sample: Int,
                entityCount: Int,
            ) = entityCount - (ends[sample] - starts[sample])

            fun entityAt(
                sample: Int,
                rank: Int,
            ): Int {
                val start = starts[sample]
                var low = start
                var high = ends[sample]
                while (low < high) {
                    val middle = (low + high) ushr 1
                    if (blocked[middle] - (middle - start) <= rank) low = middle + 1 else high = middle
                }
                return rank + low - start
            }
        }

        private val blockedTails: NegativeIndex
        private val blockedHeads: NegativeIndex

        init {
            val indexes =
                if (threads > 1 && heads.size >= 4096) {
                    runBlocking {
                        val tailIndex = async(Dispatchers.Default) { NegativeIndex(heads, relations, tails, entityCount, relationCount) }
                        val headIndex = async(Dispatchers.Default) { NegativeIndex(tails, relations, heads, entityCount, relationCount) }
                        tailIndex.await() to headIndex.await()
                    }
                } else {
                    NegativeIndex(heads, relations, tails, entityCount, relationCount) to
                        NegativeIndex(tails, relations, heads, entityCount, relationCount)
                }
            blockedTails = indexes.first
            blockedHeads = indexes.second
        }

        private val tailProbability =
            DoubleArray(relationCount) { r ->
                val h = blockedTails.groups[r]
                val t = blockedHeads.groups[r]
                if (!bernoulli || h + t == 0) 0.5 else h.toDouble() / (h + t)
            }
        private val entityLocks = Array(entityCount) { Any() }
        private val relationLocks = Array(relationCount) { Any() }

        // The caller supplies the shuffled positive index, so every positive is visited once per epoch.
        fun negativeFor(
            sample: Int,
            random: SplittableRandom,
        ): Pair<Int, Boolean>? {
            val corruptTail = random.nextDouble() < tailProbability[relations[sample]]
            val replacement = negativeEntityFor(sample, corruptTail, random)
            if (replacement != null) return replacement to corruptTail
            return negativeEntityFor(sample, !corruptTail, random)?.let { it to !corruptTail }
        }

        /** Return a replacement for the requested position, or null if all candidates are known positives. */
        fun negativeEntityFor(
            sample: Int,
            corruptTail: Boolean,
            random: java.util.random.RandomGenerator,
        ): Int? {
            val index = if (corruptTail) blockedTails else blockedHeads
            val available = index.available(sample, entityCount)
            return if (available == 0) null else index.entityAt(sample, random.nextInt(available))
        }

        /** Sample disjoint ranges of the shuffled positives, then concatenate in their original order. */
        fun <T : Any> sampleBatch(
            order: List<Int>,
            start: Int,
            end: Int,
            threads: Int,
            random: SplittableRandom,
            createPair: (Int, Int, Int, Int, Int) -> T,
        ): List<T> =
            sampleRanges(start, end, threads, random) { from, to, workerRandom ->
                val pairs = ArrayList<T>(to - from)
                for (position in from until to) {
                    val sample = order[position]
                    val (replacement, replaceTail) = negativeFor(sample, workerRandom) ?: continue
                    val head = heads[sample]
                    val tail = tails[sample]
                    pairs
                        .add(
                            createPair(
                                head,
                                tail,
                                relations[sample],
                                if (replaceTail) head else replacement,
                                if (replaceTail) replacement else tail,
                            ),
                        )
                }
                pairs
            }

        /** Draw positives with replacement and keep each one even if no corruption is available. */
        fun <T : Any> sampleLabeledBatch(
            count: Int,
            negativeRatio: Int,
            threads: Int,
            random: SplittableRandom,
            createSample: (Int, Int, Int, Int) -> T,
        ): List<T> =
            sampleRanges(0, count, threads, random) { from, to, workerRandom ->
                buildList {
                    repeat(to - from) {
                        val sample = workerRandom.nextInt(heads.size)
                        val head = heads[sample]
                        val tail = tails[sample]
                        val relation = relations[sample]
                        add(createSample(head, tail, relation, 1))
                        for (negative in 0 until negativeRatio) {
                            val (replacement, replaceTail) = negativeFor(sample, workerRandom) ?: break
                            val negativeHead = if (replaceTail) head else replacement
                            val negativeTail = if (replaceTail) replacement else tail
                            add(createSample(negativeHead, negativeTail, relation, -1))
                        }
                    }
                }
            }

        private fun <T> sampleRanges(
            start: Int,
            end: Int,
            threads: Int,
            random: SplittableRandom,
            sampleRange: (Int, Int, SplittableRandom) -> List<T>,
        ): List<T> {
            val count = end - start
            val workers = minOf(threads, (count / 128).coerceAtLeast(1))
            if (workers == 1) return sampleRange(start, end, random)
            return runBlocking {
                // Split the parent RNG before dispatch. Only the owning worker uses its child RNG.
                val parts =
                    List(workers) { worker ->
                        val workerRandom = random.split()
                        val from = start + (worker.toLong() * count / workers).toInt()
                        val to = start + ((worker + 1L) * count / workers).toInt()
                        async(Dispatchers.Default) { sampleRange(from, to, workerRandom) }
                    }.awaitAll()
                parts.flatten()
            }
        }

        fun run(
            epochs: Int,
            batches: Int,
            threads: Int,
            scratchWidth: Int,
            update: (Int, Int, Int, Int, Boolean, Array<DoubleArray>) -> Double,
            onEpoch: (Int, Double) -> Unit,
        ) {
            require(epochs >= 0 && batches > 0 && threads > 0)
            if (heads.isEmpty()) return
            val batchCount = minOf(batches, heads.size)
            val batchSize = heads.size / batchCount
            val remainder = heads.size % batchCount
            val workers = minOf(threads, (batchSize + if (remainder > 0) 1 else 0).coerceAtLeast(1))
            val seed = SplittableRandom()
            val randoms = Array(workers) { seed.split() }
            val scratch = Array(workers) { Array(4) { DoubleArray(scratchWidth) } }

            fun train(
                worker: Int,
                count: Int,
            ): Double {
                val random = randoms[worker]
                var loss = 0.0
                repeat(count) {
                    val sample = random.nextInt(heads.size)
                    val r = relations[sample]
                    var replaceTail = random.nextDouble() < tailProbability[r]
                    var index = if (replaceTail) blockedTails else blockedHeads
                    var available = index.available(sample, entityCount)
                    if (available == 0) {
                        replaceTail = !replaceTail
                        index = if (replaceTail) blockedTails else blockedHeads
                        available = index.available(sample, entityCount)
                        if (available == 0) return@repeat
                    }
                    val replacement = index.entityAt(sample, random.nextInt(available))
                    val h = heads[sample]
                    val t = tails[sample]
                    val first = minOf(h, t, replacement)
                    val last = maxOf(h, t, replacement)
                    val middle = (h.toLong() + t + replacement - first - last).toInt()
                    // Every transaction takes the relation lock and then entity locks in ID order.
                    // This protects all vector and projection updates, including normalization.
                    loss +=
                        synchronized(relationLocks[r]) {
                            synchronized(entityLocks[first]) {
                                synchronized(entityLocks[middle]) {
                                    synchronized(entityLocks[last]) {
                                        update(h, r, t, replacement, replaceTail, scratch[worker])
                                    }
                                }
                            }
                        }
                }
                return loss
            }
            runBlocking {
                repeat(epochs) { epoch ->
                    var loss = 0.0
                    repeat(batchCount) { batch ->
                        val samples = batchSize + if (batch < remainder) 1 else 0
                        val active = minOf(workers, samples)
                        if (active == 1) {
                            loss += train(0, samples)
                        } else {
                            loss +=
                                List(active) { worker ->
                                    async(Dispatchers.Default) { train(worker, samples / active + if (worker < samples % active) 1 else 0) }
                                }.awaitAll().sum()
                        }
                    }
                    onEpoch(epoch, loss)
                }
            }
        }
    }

/** Worker-owned gradients. Array keys identify parameters by reference. */
internal class BatchGradients {
    val rows = LinkedHashMap<DoubleArray, DoubleArray>()
    var loss = 0.0

    fun gradient(row: DoubleArray): DoubleArray = rows.getOrPut(row) { DoubleArray(row.size) }

    fun merge(other: BatchGradients) {
        loss += other.loss
        for ((row, values) in other.rows) {
            val target = rows[row]
            if (target == null) {
                rows[row] = values
            } else {
                for (i in target.indices) target[i] += values[i]
            }
        }
    }
}

/** Each worker reads the same immutable minibatch parameters. Updates begin only after all workers join. */
internal fun <T> parallelGradients(
    pairs: List<T>,
    threads: Int,
    accumulate: (T, BatchGradients) -> Unit,
): BatchGradients {
    val workers = minOf(threads, (pairs.size / 32).coerceAtLeast(1))
    if (workers == 1) return BatchGradients().also { result -> pairs.forEach { accumulate(it, result) } }
    return runBlocking {
        val parts =
            List(workers) { worker ->
                async(Dispatchers.Default) {
                    val result = BatchGradients()
                    val start = (worker.toLong() * pairs.size / workers).toInt()
                    val end = ((worker + 1L) * pairs.size / workers).toInt()
                    for (i in start until end) accumulate(pairs[i], result)
                    result
                }
            }.awaitAll()
        parts.first().also { merged -> for (i in 1 until parts.size) merged.merge(parts[i]) }
    }
}

internal fun parallelRows(
    count: Int,
    threads: Int,
    action: (Int) -> Unit,
) {
    parallelRowRanges(count, threads) { start, end ->
        for (i in start until end) action(i)
    }
}

internal fun parallelRowRanges(
    count: Int,
    threads: Int,
    action: (Int, Int) -> Unit,
) {
    val workers = minOf(threads, (count / 128).coerceAtLeast(1))
    if (workers == 1) {
        action(0, count)
    } else {
        runBlocking {
            repeat(workers) { worker ->
                launch(Dispatchers.Default) {
                    val start = (worker.toLong() * count / workers).toInt()
                    val end = ((worker + 1L) * count / workers).toInt()
                    action(start, end)
                }
            }
        }
    }
}
