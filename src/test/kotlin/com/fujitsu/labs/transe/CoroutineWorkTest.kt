package com.fujitsu.labs.transe

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotSame
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.file.Files

class CoroutineWorkTest {
    @Test
    fun sharedUpdatesAreAtomicAndEverySampleIsProcessed() {
        val size = 1003
        val heads = IntArray(size) { it % 2 }
        val relations = IntArray(size) { it % 3 }
        val tails = IntArray(size) { 2 + it % 2 }
        val entityUpdates = IntArray(8)
        val relationUpdates = IntArray(3)
        var totalLoss = 0.0
        val training = CoroutineTraining(heads, relations, tails, 8, 3, true)
        training.run(10, 7, 8, 4, { h, r, t, replacement, replaceTail, scratch ->
            val nh = if (replaceTail) h else replacement
            val nt = if (replaceTail) replacement else t
            assertFalse((0 until size).any { heads[it] == nh && relations[it] == r && tails[it] == nt })
            // These ordinary read/modify/write operations would lose increments if concurrently accessed.
            entityUpdates[h]++
            entityUpdates[t]++
            entityUpdates[replacement]++
            relationUpdates[r]++
            scratch[0][0] += 1.0
            1.0
        }) { _, loss -> totalLoss += loss }
        assertEquals(size * 10, relationUpdates.sum())
        assertEquals(size * 10 * 3, entityUpdates.sum())
        assertEquals(size * 10.0, totalLoss, 0.0)
    }

    @Test
    fun denseGraphAndBatchRemainderTerminate() {
        val training = CoroutineTraining(intArrayOf(0), intArrayOf(0), intArrayOf(0), 1, 1, false)
        var loss = -1.0
        training.run(2, 100, 8, 0, { _, _, _, _, _, _ -> error("No valid negative exists") }) { _, value -> loss = value }
        assertEquals(0.0, loss, 0.0)
        val sparse = CoroutineTraining(intArrayOf(0), intArrayOf(0), intArrayOf(1), 3, 1, false)
        sparse.run(1, 100, 8, 0, { _, _, _, _, _, _ -> 1.0 }) { _, value -> loss = value }
        assertEquals(1.0, loss, 0.0)
    }

    @Test
    fun parallelNegativeSamplingPreservesOrderAndExcludesAllPositiveTriples() {
        val entityCount = 8
        val positives =
            buildList {
                // Relation 0 is fully dense. Neither endpoint can be corrupted.
                for (h in 0 until entityCount) for (t in 0 until entityCount) add(Triple(h, 0, t))
                // Relation 1 has a dense tail group; relation 2 has a dense head group.
                for (entity in 0 until entityCount) {
                    add(Triple(0, 1, entity))
                    add(Triple(entity, 2, 0))
                }
                repeat(4099) { add(Triple(it % entityCount, 3, (it + 1) % entityCount)) }
            }
        val known = positives.toSet()
        val training =
            CoroutineTraining(
                positives.map { it.first }.toIntArray(),
                positives.map { it.second }.toIntArray(),
                positives.map { it.third }.toIntArray(),
                entityCount,
                4,
                true,
            )
        val order = positives.indices.shuffled(kotlin.random.Random(42))

        data class Pair(
            val positive: Triple<Int, Int, Int>,
            val negative: Triple<Int, Int, Int>,
        )

        fun generate(threads: Int): List<Pair> {
            val random = java.util.SplittableRandom(42)
            return training.sampleBatch(order, 7, order.size - 3, threads, random) { h, t, r, nh, nt ->
                Pair(Triple(h, r, t), Triple(nh, r, nt))
            }
        }
        for (threads in listOf(1, 8)) {
            val pairs = generate(threads)
            assertEquals(order.subList(7, order.size - 3).map { positives[it] }.filter { it.second != 0 }, pairs.map { it.positive })
            assertEquals(pairs, generate(threads))
            for ((positive, negative) in pairs) {
                assertFalse(negative in known)
                assertTrue(negative.first in 0 until entityCount && negative.third in 0 until entityCount)
                assertEquals(positive.second, negative.second)
                assertTrue((positive.first == negative.first) xor (positive.third == negative.third))
                if (positive.second == 1) assertEquals(positive.third, negative.third)
                if (positive.second == 2) assertEquals(positive.first, negative.first)
            }
        }
        val empty = training.sampleBatch(order, 0, 0, 8, java.util.SplittableRandom(42)) { _, _, _, _, _ -> 1 }
        assertTrue(empty.isEmpty())
    }

    @Test
    fun preparedGraphAndParallelIndexesCanBeReusedSafely() {
        val config = Files.createTempFile("prepare-graph", ".properties")
        try {
            Files.writeString(config, "n=4\nrate=0.001\nmargin=1\nmethod=1\nl1Flag=true\nnbatches=7\nnepoch=1\nthreads=8\n")
            val entities = List(64) { "e$it" }
            val relations = List(4) { "r$it" }
            // A non-random-access list and repeated positive triples exercise both encoding and integer sorting.
            val triples = java.util.LinkedList(List(5003) { Triple(entities[it % 64], entities[(it * 7 + 1) % 64], relations[it % 4]) })
            val model = TransE(config.toString())
            model.prepare(entities, relations, triples)
            val sampler = model.batchSampler()
            assertSame(sampler, model.batchSampler())
            val sequential =
                CoroutineTraining(
                    triples.map { model.entity2id.getValue(it.first) }.toIntArray(),
                    triples.map { model.relation2id.getValue(it.third) }.toIntArray(),
                    triples.map { model.entity2id.getValue(it.second) }.toIntArray(),
                    entities.size,
                    relations.size,
                    true,
                    1,
                )
            val expectedRandom = java.util.SplittableRandom(42)
            val actualRandom = java.util.SplittableRandom(42)
            for (i in triples.indices) assertEquals(sequential.negativeFor(i, expectedRandom), sampler.negativeFor(i, actualRandom))

            val pretraining = TransE(config.toString())
            pretraining.copyPreparedGraphFrom(model)
            assertSame(sampler, pretraining.batchSampler())
            model.prepare(listOf("x", "y"), listOf("s"), listOf(Triple("x", "y", "s")))
            assertNotSame(sampler, model.batchSampler())
            assertEquals(setOf("x", "y"), model.entity2id.keys)
            assertEquals(entities.toSet(), pretraining.entity2id.keys)
            assertSame(sampler, pretraining.batchSampler())
            pretraining.run()
            assertEquals(entities.toSet(), pretraining.predictTail0("e0", "r0").keys)
        } finally {
            Files.deleteIfExists(config)
        }
    }

    @Test
    fun chunkedScoresAndDirectRanksAgreeWithSortedScores() {
        val size = 5000
        val ids = IntArray(size) { it }
        val names = ids.map { "entity-$it" }
        val sequential = scoreCandidates(ids, names, 1, 200) { (it % 9).toDouble() }
        val parallel = scoreCandidates(ids, names, 8, 200) { (it % 9).toDouble() }
        val ranked = sequential.ranked()
        assertEquals(ranked, parallel.ranked())
        assertEquals(ranked.keys.toList(), parallel.ranked().keys.toList())
        for ((index, name) in ranked.keys.withIndex()) {
            assertEquals(index + 1, parallel.rank(name))
        }
        assertNull(parallel.rank("unknown"))
    }

    @Test
    fun primitiveRankingMatchesStableSortingForAllThresholds() {
        val values = doubleArrayOf(3.0, -0.0, 0.0, Double.NaN, 2.0, 2.0, Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY, 1.0)
        for (count in listOf(0, 1, 2, 127, 128, 129, 1025)) {
            val names = List(count) { "candidate-$it" }
            val scores = DoubleArray(count) { values[it % values.size] }
            val candidates = CandidateScores(names, scores)
            for (threshold in listOf(Double.NEGATIVE_INFINITY, 0.0, 2.0, Double.POSITIVE_INFINITY, Double.NaN)) {
                val expected =
                    scores.indices
                        .filter { scores[it] < threshold }
                        .sortedBy { scores[it] }
                        .associate { names[it] to scores[it] }
                val actual = candidates.ranked { it < threshold }
                assertEquals(expected, actual)
                assertEquals(expected.keys.toList(), actual.keys.toList())
            }
            val expected = scores.indices.sortedBy { scores[it] }.associate { names[it] to scores[it] }
            assertEquals(expected.keys.toList(), candidates.ranked().keys.toList())
            assertEquals(expected, candidates.ranked())
        }
    }

    @Test
    fun parallelPredictionScorersOwnTheirScratchStorage() {
        val count = 4099
        val ids = IntArray(count) { it }
        val names = ids.map { "e$it" }
        val scores =
            scoreCandidatesWithWorker(ids, names, 8, 500) {
                val scratch = DoubleArray(4)
                val score: (Int) -> Double = { id ->
                    for (i in scratch.indices) scratch[i] = id.toDouble() + i
                    scratch.sum()
                }
                score
            }.ranked()
        for (id in ids) assertEquals(4.0 * id + 6.0, scores.getValue(names[id]), 0.0)
    }

    @Test
    fun trainedModelsKeepFiniteScoresAndRoundTripWithParallelUpdates() {
        val config = Files.createTempFile("coroutine-test", ".properties")
        val saved = Files.createTempFile("coroutine-test", ".bin")
        try {
            Files.writeString(config, "n=12\nrate=0.001\nmargin=1\nmethod=1\nl1Flag=true\nnbatches=7\nnepoch=20\nthreads=8\n")
            val factories: List<(String) -> Embedding> = listOf(::TransE, ::TransD, ::TransH, ::TransR)
            val entities = List(32) { "e$it" }
            val relations = List(3) { "r$it" }
            val triples = List(257) { Triple(entities[it % 32], entities[(it * 3 + 1) % 32], relations[it % 3]) }
            for (factory in factories) {
                val model = factory(config.toString())
                model.prepare(entities, relations, triples).run()
                assertTrue(model.entityVec.all { row -> row.all(Double::isFinite) })
                assertTrue(model.relationVec.all { row -> row.all(Double::isFinite) })
                val tail = model.predictTail0("e0", "r0")
                val head = model.predictHead0("r0", "e1")
                val relation = model.predictRelation0("e0", "e1")
                assertTrue((tail.values + head.values + relation.values).all(Double::isFinite))
                for ((index, candidate) in tail.keys.withIndex()) assertEquals(index + 1, model.tailScores("e0", "r0").rank(candidate))
                model.saveVectors(saved.toString())
                val loaded = factory(config.toString())
                loaded.loadVectors(saved.toString())
                assertEquals(tail, loaded.predictTail0("e0", "r0"))
                assertEquals(head, loaded.predictHead0("r0", "e1"))
                assertEquals(relation, loaded.predictRelation0("e0", "e1"))
            }
        } finally {
            Files.deleteIfExists(config)
            Files.deleteIfExists(saved)
        }
    }
}
