package com.fujitsu.labs.transe

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.util.SplittableRandom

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
    fun parallelSamplerPreservesEveryDrawAndExcludesKnownPositives() {
        val sampler = CoroutineTraining(intArrayOf(0, 1), intArrayOf(0, 0), intArrayOf(1, 2), 3, 1, false)

        data class Sample(
            val head: Int,
            val tail: Int,
            val relation: Int,
            val label: Int,
        )
        val random = SplittableRandom(42)
        val expected =
            sampler.sampleLabeledBatch(128, 2, 1, random.split(), ::Sample) +
                sampler.sampleLabeledBatch(129, 2, 1, random.split(), ::Sample)
        val actual = sampler.sampleLabeledBatch(257, 2, 2, SplittableRandom(42), ::Sample)

        assertEquals(expected, actual)
        assertEquals(257 * 3, actual.size)
        val known = setOf(0 to 1, 1 to 2)
        actual.chunked(3).forEach { (positive, firstNegative, secondNegative) ->
            assertEquals(1, positive.label)
            assertTrue(positive.head to positive.tail in known)
            for (negative in listOf(firstNegative, secondNegative)) {
                assertEquals(-1, negative.label)
                assertEquals(positive.relation, negative.relation)
                assertTrue((positive.head != negative.head) xor (positive.tail != negative.tail))
                assertFalse(negative.head to negative.tail in known)
            }
        }
    }

    @Test
    fun trainsAndValidatesWithMultipleWorkers() {
        val params = temporaryFolder.newFile()
        params.writeText(
            """
            n=2
            rate=0.05
            method=0
            margin=1
            l1Flag=true
            nbatches=1
            nepoch=2
            threads=2
            complex.validationInterval=1
            """.trimIndent(),
        )
        val entities = List(257) { "entity-$it" }
        val triples =
            entities.mapIndexed { index, head ->
                Triple(head, entities[(index + 1) % entities.size], "r")
            }
        val model = ComplEx(params.path).prepare(entities, listOf("r"), triples)
        model.run(triples)

        assertTrue(model.entityVec.all { row -> row.all { it.isFinite() } })
        val validation = entities.indices.map { Triple(it, 0, (it + 1) % entities.size) }
        val known = validation.toSet()
        val sequentialMrr = validation.sumOf { model.filteredMrr(listOf(it), known) } / validation.size
        assertEquals(sequentialMrr, model.filteredMrr(validation, known), 1e-12)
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
