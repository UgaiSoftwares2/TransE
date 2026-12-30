package com.fujitsu.labs.transe

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import smile.clustering.KMeans
import smile.math.MathEx
import smile.math.distance.EuclideanDistance
import java.util.Random

class VectorSearchTest {
    @Test(timeout = 60000)
    fun parallelSearchMatchesExhaustiveEuclideanRanking() {
        val random = Random(17)
        val vectors = Array(3000) { DoubleArray(200) { random.nextDouble() - 0.5 } }
        val names = vectors.indices.associateWith { "e$it" }
        val model =
            TransE().apply {
                entityVec = vectors
                id2entity = names.toMutableMap()
            }
        val index = model.getEntitySearch()
        val distance = EuclideanDistance()
        val queries = Array(8) { DoubleArray(200) { random.nextDouble() - 0.5 } }
        val expected =
            queries.map { query ->
                vectors.indices.sortedWith(compareBy<Int> { distance.d(query, vectors[it]) }.thenBy { it })
            }
        runBlocking {
            val jobs =
                queries.mapIndexed { i, query ->
                    async(Dispatchers.Default) {
                        for (k in listOf(5, 100, vectors.size + 1)) {
                            val actual = index.search(query, k).reversedArray()
                            assertEquals(expected[i].take(k), actual.map { it.index })
                            actual.forEach { neighbor ->
                                assertEquals(distance.d(query, vectors[neighbor.index]), neighbor.distance, 1e-10)
                            }
                        }
                    }
                }
            jobs.forEach { it.await() }
        }
    }

    @Test
    fun tiesRadiusAndSelfExclusionAreHandled() {
        val vectors = arrayOf(doubleArrayOf(0.0, 0.0), doubleArrayOf(-1.0, 0.0), doubleArrayOf(1.0, 0.0), doubleArrayOf(2.0, 0.0))
        val names = vectors.indices.associateWith { "e$it" }
        val search = ParallelLinearSearch(vectors, names)
        val query = vectors[0]
        assertEquals(listOf(1, 2, 3), search.search(query, 4).reversedArray().map { it.index })
        assertEquals(1, search.nearest(query).index)
        val inclusive = search.within(query, 1.0, includeSelf = false, inclusive = true)
        assertEquals(listOf(1, 2), inclusive.map { it.index })
        val strict = search.within(query, 1.0, includeSelf = true, inclusive = false)
        assertEquals(listOf(0), strict.map { it.index })
        val radiusResult = mutableListOf<smile.neighbor.Neighbor<DoubleArray, String>>()
        search.search(query, 1.0, radiusResult)
        assertEquals(listOf(1, 2), radiusResult.map { it.index })
    }

    @Test
    fun sampledClusteringAssignsEveryVectorAndPreservesQuality() {
        val random = Random(31)
        val vectors = Array(3000) { i -> DoubleArray(12) { (i % 3) * 10.0 + random.nextGaussian() * 0.1 } }
        MathEx.setSeed(2026)
        val sampled = TransE().apply { entityVec = vectors }.getCluster(3)
        MathEx.setSeed(2026)
        val full = KMeans.fit(vectors, 3, 100)
        assertEquals("Sampled K-Means", sampled.name())
        assertEquals(vectors.size, sampled.group().size)
        assertEquals(vectors.size, (0 until sampled.k()).sumOf { sampled.size(it) })
        for (i in vectors.indices) {
            assertEquals(sampled.predict(vectors[i]), sampled.group(i))
            val distance = sampled.distance().applyAsDouble(sampled.center(sampled.group(i)), vectors[i])
            assertEquals(distance * distance, sampled.proximity(i), 1e-12)
        }
        assertTrue("sampled=${sampled.distortion()}, full=${full.distortion()}", sampled.distortion() <= full.distortion() * 1.05)
    }

    @Test
    fun modelSearchUsesCurrentEntityAndRelationVectors() {
        val model =
            TransE().apply {
                entityVec = arrayOf(doubleArrayOf(0.0), doubleArrayOf(2.0))
                id2entity = mutableMapOf(0 to "a", 1 to "b")
                relationVec = arrayOf(doubleArrayOf(1.0), doubleArrayOf(3.0))
                id2relation = mutableMapOf(0 to "r", 1 to "s")
            }
        val query = doubleArrayOf(0.1)
        assertEquals("a", model.getNearestNeighbour(query, 1).single().value)
        assertEquals("r", model.getRelationTree().nearest(query).value)
        model.entityVec = arrayOf(doubleArrayOf(5.0), doubleArrayOf(0.0))
        model.relationVec = arrayOf(doubleArrayOf(5.0), doubleArrayOf(0.0))
        assertEquals("b", model.getEntityTree().nearest(query).value)
        assertEquals("s", model.getRelationSearch().nearest(query).value)
    }

    @Test
    fun smallDatasetsUseAllPoints() {
        val vectors = Array(12) { i -> doubleArrayOf((i % 3) * 10.0, i.toDouble() / 10) }
        MathEx.setSeed(2026)
        val expected = KMeans.fit(vectors, 3, 100)
        MathEx.setSeed(2026)
        val actual = sampledKMeans(vectors, 3)
        assertEquals(expected.group().toList(), actual.group().toList())
        assertEquals(expected.distortion(), actual.distortion(), 1e-12)
    }
}
