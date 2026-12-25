package com.fujitsu.labs.transe

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.util.SplittableRandom

class DistMultTest {
    @get:Rule
    val temporaryFolder = TemporaryFolder()

    @Test
    fun diagonalScoreIsSymmetricAcrossPredictionApis() {
        val model = DistMult().prepare(listOf("a", "b"), listOf("r", "s"), emptyList())
        model.entityVec = arrayOf(doubleArrayOf(1.0, 2.0), doubleArrayOf(3.0, -1.0))
        model.relationVec = arrayOf(doubleArrayOf(2.0, 1.0), doubleArrayOf(-1.0, 1.0))

        assertEquals(-4.0, model.predictTail0("a", "r").getValue("b"), 0.0)
        assertEquals(-4.0, model.predictTail0("b", "r").getValue("a"), 0.0)
        assertEquals(-4.0, model.predictHead0("r", "b").getValue("a"), 0.0)
        assertEquals(mapOf("r" to -4.0), model.predictRelation("a", "b", 0.0))
        assertEquals(mapOf("b" to -4.0), model.predictTail00("a", "r", setOf("b")))
        assertTrue(model.classify("a", "r", "b", 0.0))
        assertFalse(model.classify("a", "r", "b", -4.0))
    }

    @Test
    fun samplesEachPositionIndependentlyAndExcludesKnownPositives() {
        // Known positives are (0,r,0) and (0,r,1).
        val sampler = CoroutineTraining(intArrayOf(0, 0), intArrayOf(0, 0), intArrayOf(0, 1), 2, 1, false)
        val random = SplittableRandom(42)
        assertEquals(1, sampler.negativeEntityFor(0, false, random))
        assertNull(sampler.negativeEntityFor(0, true, random))
    }

    @Test
    fun parallelTrainingNormalizesEntitiesAndRoundTrips() {
        val params = temporaryFolder.newFile()
        params.writeText(
            """
            n=4
            rate=0.1
            method=0
            margin=1
            l1Flag=false
            nbatches=1
            nepoch=3
            threads=2
            """.trimIndent(),
        )
        val triples = List(64) { Triple("a", "a", "r") } + Triple("b", "c", "r")
        val model = DistMult(params.path).prepare(listOf("a", "b", "c"), listOf("r"), triples)
        model.run()
        for (row in model.entityVec) {
            assertEquals(1.0, row.sumOf { it * it }, 1e-12)
        }
        assertTrue(model.relationVec.single().all { it.isFinite() })

        val saved = temporaryFolder.newFile()
        model.saveVectors(saved.path)
        val loaded = DistMult()
        loaded.loadVectors(saved.path)
        assertEquals(model.predictHead0("r", "c"), loaded.predictHead0("r", "c"))
        assertEquals(model.predictTail0("b", "r"), loaded.predictTail0("b", "r"))
        assertEquals(model.predictRelation0("b", "c"), loaded.predictRelation0("b", "c"))
    }
}
