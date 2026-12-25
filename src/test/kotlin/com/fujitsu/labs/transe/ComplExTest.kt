package com.fujitsu.labs.transe

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class ComplExTest {
    @get:Rule
    val temporaryFolder = TemporaryFolder()

    @Test
    fun imaginaryRelationDistinguishesBothDirectionsAcrossPredictionApis() {
        val model = ComplEx().prepare(listOf("a", "b", "c"), listOf("r", "s"), emptyList())
        model.entityVec = arrayOf(doubleArrayOf(1.0, 0.0), doubleArrayOf(0.0, 1.0), doubleArrayOf(0.0, 2.0))
        model.relationVec = arrayOf(doubleArrayOf(0.0, 1.0), doubleArrayOf(0.0, -1.0))

        assertEquals(-1.0, model.predictTail0("a", "r").getValue("b"), 0.0)
        assertEquals(1.0, model.predictTail0("b", "r").getValue("a"), 0.0)
        assertEquals(mapOf("a" to -1.0), model.predictHead("r", "b", 0.0))
        assertEquals(mapOf("r" to -1.0), model.predictRelation("a", "b", 0.0))
        assertEquals(mapOf("b" to -1.0), model.predictTail00("a", "r", setOf("b")))
        assertTrue(model.classify("a", "r", "b", 0.0))
        assertFalse(model.classify("b", "r", "a", 0.0))

        val validation = listOf(Triple(0, 0, 1))
        assertEquals(0.75, model.filteredMrr(validation, emptySet()), 0.0)
        assertEquals(1.0, model.filteredMrr(validation, setOf(Triple(0, 0, 2))), 0.0)
    }

    @Test
    fun denseGraphCanTrainWithoutNegativesAndRoundTrip() {
        val params = temporaryFolder.newFile()
        params.writeText(
            """
            n=2
            rate=0.05
            method=0
            margin=1
            l1Flag=true
            nbatches=100
            nepoch=3
            threads=2
            complex.negativeRatio=5
            complex.validationInterval=1
            """.trimIndent(),
        )
        val triple = Triple("a", "a", "r")
        val model = ComplEx(params.path).prepare(listOf("a"), listOf("r"), listOf(triple))
        model.run(listOf(triple))
        assertEquals(4, model.entityVec.single().size)
        assertTrue(model.entityVec.single().all { it.isFinite() })
        assertTrue(model.relationVec.single().all { it.isFinite() })

        val file = temporaryFolder.newFile()
        model.saveVectors(file.path)
        val restored = ComplEx()
        restored.loadVectors(file.path)
        assertEquals(model.predictHead0("r", "a"), restored.predictHead0("r", "a"))
        assertEquals(model.predictTail0("a", "r"), restored.predictTail0("a", "r"))
        assertEquals(model.predictRelation0("a", "a"), restored.predictRelation0("a", "a"))
    }
}
