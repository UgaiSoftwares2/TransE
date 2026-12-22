package com.fujitsu.labs.transe

import org.junit.Assert.*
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
