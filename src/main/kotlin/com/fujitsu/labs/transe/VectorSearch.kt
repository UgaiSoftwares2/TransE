package com.fujitsu.labs.transe

import smile.clustering.CentroidClustering
import smile.clustering.KMeans
import smile.neighbor.KNNSearch
import smile.neighbor.Neighbor
import smile.neighbor.RNNSearch
import java.util.concurrent.ForkJoinPool
import java.util.stream.IntStream
import kotlin.math.sqrt
import kotlin.random.Random

private const val SAMPLE_SIZE = 1500
private const val KMEANS_ITERATIONS = 100
private const val MIN_PARALLEL_WORK = 250_000L
private const val SMALL_TOP_K = 64

/** Fit centroids on a reproducible subset, then assign every original vector to a centroid. */
internal fun sampledKMeans(
    data: Array<DoubleArray>,
    k: Int,
): CentroidClustering<DoubleArray, DoubleArray> {
    require(k > 0 && k <= data.size) { "Invalid number of clusters: $k" }
    val sampleSize = minOf(data.size.toLong(), maxOf(SAMPLE_SIZE.toLong(), k.toLong() * 10)).toInt()
    if (sampleSize == data.size) return KMeans.fit(data, k, KMEANS_ITERATIONS)

    val sample =
        data.indices
            .shuffled(Random(17))
            .take(sampleSize)
            .map { data[it] }
            .toTypedArray()
    if (sample
            .asSequence()
            .distinctBy { it.toList() }
            .take(k)
            .count() < k
    ) {
        return KMeans.fit(data, k, KMEANS_ITERATIONS)
    }
    val fitted = KMeans.fit(sample, k, KMEANS_ITERATIONS)
    val centers = fitted.centers()
    val distance = fitted.distance()
    val groups = IntArray(data.size)
    val proximity = DoubleArray(data.size)
    parallelRanges(data.size, data.size.toLong() * data[0].size * k) { _, start, end ->
        for (i in start until end) {
            var group = 0
            var best = distance.applyAsDouble(centers[0], data[i])
            for (j in 1 until centers.size) {
                val value = distance.applyAsDouble(centers[j], data[i])
                if (value < best) {
                    best = value
                    group = j
                }
            }
            groups[i] = group
            // Smile KMeans stores squared Euclidean proximity.
            proximity[i] = best * best
        }
    }
    return CentroidClustering("Sampled K-Means", centers, distance, groups, proximity)
}

/** Exact Euclidean search. Every worker owns its range and its local result buffer. */
class ParallelLinearSearch internal constructor(
    private val vectors: Array<DoubleArray>,
    private val names: Map<Int, String>,
) : KNNSearch<DoubleArray, String>,
    RNNSearch<DoubleArray, String> {
    override fun nearest(q: DoubleArray): Neighbor<DoubleArray, String> =
        search(q, 1).lastOrNull() ?: throw NoSuchElementException("No eligible neighbor")

    // Smile's KDTree search returns the nearest neighbors in descending distance order.
    override fun search(
        q: DoubleArray,
        k: Int,
    ): Array<Neighbor<DoubleArray, String>> {
        require(k > 0) { "Neighbor count must be positive" }
        val count = minOf(k, vectors.size)
        if (count == 0) return emptyArray()
        require(q.size == vectors[0].size) { "Vector dimensions differ" }

        if (count > SMALL_TOP_K) {
            val distances = distances(q, includeSelf = false)
            val ranked =
                distances.indices
                    .filter { vectors[it] !== q }
                    .sortedWith(compareBy<Int> { distances[it] }.thenBy { it })
                    .take(count)
            return ranked.asReversed().map { neighbor(it, distances[it]) }.toTypedArray()
        }

        val workers = workerCount(vectors.size, vectors.size.toLong() * q.size)
        val partials = arrayOfNulls<TopCandidates>(workers)
        parallelRanges(vectors.size, vectors.size.toLong() * q.size) { worker, start, end ->
            val top = TopCandidates(minOf(count, end - start))
            for (i in start until end) {
                if (vectors[i] !== q) top.offer(i, squaredDistance(q, vectors[i]))
            }
            partials[worker] = top
        }
        val merged = TopCandidates(count)
        for (partial in partials) {
            val top = checkNotNull(partial)
            for (i in 0 until top.size) merged.offer(top.indices[i], top.distances[i])
        }
        return Array(merged.size) { i ->
            val position = merged.size - 1 - i
            neighbor(merged.indices[position], merged.distances[position])
        }
    }

    override fun search(
        q: DoubleArray,
        radius: Double,
        neighbors: MutableList<Neighbor<DoubleArray, String>>,
    ) {
        require(radius > 0) { "Search radius must be positive" }
        neighbors.addAll(within(q, radius, includeSelf = false, inclusive = true))
    }

    internal fun within(
        q: DoubleArray,
        radius: Double,
        includeSelf: Boolean,
        inclusive: Boolean,
    ): List<Neighbor<DoubleArray, String>> {
        if (radius < 0 || radius.isNaN() || vectors.isEmpty()) return emptyList()
        val distances = distances(q, includeSelf)
        return distances.indices
            .asSequence()
            .filter { includeSelf || vectors[it] !== q }
            .filter { index ->
                val distance = sqrt(distances[index])
                if (inclusive) distance <= radius else distance < radius
            }.sortedWith(compareBy<Int> { distances[it] }.thenBy { it })
            .map { neighbor(it, distances[it]) }
            .toList()
    }

    private fun distances(
        query: DoubleArray,
        includeSelf: Boolean,
    ): DoubleArray {
        require(query.size == vectors[0].size) { "Vector dimensions differ" }
        val result = DoubleArray(vectors.size)
        parallelRanges(vectors.size, vectors.size.toLong() * query.size) { _, start, end ->
            for (i in start until end) {
                result[i] = if (!includeSelf && vectors[i] === query) Double.NaN else squaredDistance(query, vectors[i])
            }
        }
        return result
    }

    private fun neighbor(
        index: Int,
        squared: Double,
    ): Neighbor<DoubleArray, String> = Neighbor(vectors[index], names.getValue(index), index, sqrt(squared))

    private class TopCandidates(
        capacity: Int,
    ) {
        val indices = IntArray(capacity)
        val distances = DoubleArray(capacity)
        var size = 0
            private set

        fun offer(
            index: Int,
            distance: Double,
        ) {
            if (size == indices.size) {
                val worst = size - 1
                if (compare(distance, index, distances[worst], indices[worst]) >= 0) return
            } else {
                size++
            }
            var position = size - 1
            while (position > 0 && compare(distance, index, distances[position - 1], indices[position - 1]) < 0) {
                distances[position] = distances[position - 1]
                indices[position] = indices[position - 1]
                position--
            }
            indices[position] = index
            distances[position] = distance
        }

        private fun compare(
            first: Double,
            firstId: Int,
            second: Double,
            secondId: Int,
        ): Int {
            val distanceOrder = first.compareTo(second)
            return if (distanceOrder == 0) firstId.compareTo(secondId) else distanceOrder
        }
    }
}

private fun squaredDistance(
    first: DoubleArray,
    second: DoubleArray,
): Double {
    require(first.size == second.size) { "Vector dimensions differ" }
    var sum = 0.0
    for (i in first.indices) {
        val difference = first[i] - second[i]
        sum += difference * difference
    }
    return sum
}

private fun workerCount(
    count: Int,
    work: Long,
): Int =
    minOf(
        Runtime.getRuntime().availableProcessors(),
        ForkJoinPool.getCommonPoolParallelism() + 1,
        count.coerceAtLeast(1),
        (work / MIN_PARALLEL_WORK).coerceIn(1, Int.MAX_VALUE.toLong()).toInt(),
    )

private fun parallelRanges(
    count: Int,
    work: Long,
    action: (Int, Int, Int) -> Unit,
) {
    val workers = workerCount(count, work)
    if (workers == 1) {
        action(0, 0, count)
    } else {
        IntStream.range(0, workers).parallel().forEach { worker ->
            val start = (worker.toLong() * count / workers).toInt()
            val end = ((worker + 1L) * count / workers).toInt()
            action(worker, start, end)
        }
    }
}
