package com.fujitsu.labs.transe

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ObjectInputStream
import kotlin.math.sqrt

class SparseAdamTest {
    @get:Rule
    val temporaryFolder = TemporaryFolder()

    @Test
    fun biasCorrectionUsesSeparateStepsAndResetClearsHistory() {
        val optimizer = SparseAdam(0.1)
        val a = doubleArrayOf(1.0)
        val b = doubleArrayOf(2.0)
        val first = doubleArrayOf(2.0)
        val next = doubleArrayOf(-1.0)
        optimizer.update(a, first)
        optimizer.update(b, next)
        val afterFirstA = 1.0 - 0.1 * 2.0 / (2.0 + 1e-8)
        val afterFirstB = 2.0 + 0.1 / (1.0 + 1e-8)
        assertEquals(afterFirstA, a[0], 1e-12)
        assertEquals(afterFirstB, b[0], 1e-12)

        optimizer.update(a, next)
        val firstMoment = (0.9 * 0.1 * 2.0 - 0.1) / (1.0 - 0.9 * 0.9)
        val secondMoment = (0.999 * 0.001 * 4.0 + 0.001) / (1.0 - 0.999 * 0.999)
        assertEquals(afterFirstA - 0.1 * firstMoment / (sqrt(secondMoment) + 1e-8), a[0], 1e-12)
        assertEquals(afterFirstB, b[0], 1e-12)

        val beforeResetUpdate = a[0]
        optimizer.reset()
        optimizer.update(a, first)
        assertEquals(beforeResetUpdate - 0.1 * 2.0 / (2.0 + 1e-8), a[0], 1e-12)
    }

    @Test
    fun entityAndRelationIdentityReceivesOneAdamStep() {
        val params = temporaryFolder.newFile("shared.properties")
        params.writeText("n=1\nrate=0.1\nmethod=0\nmargin=10\nl1Flag=true\nnbatches=1\nnepoch=1\noptimizer=adam\n")
        val model = TransE(params.path)
        val shared = doubleArrayOf(0.5)
        model.entityVec = arrayOf(shared, doubleArrayOf(0.2), doubleArrayOf(2.0))
        Embedding::class.java.getDeclaredField("relationVec").apply { isAccessible = true }.set(model, arrayOf(shared))

        // The shared head and predicate receive a combined gradient of 4.
        model.updateBatch(listOf(TransE.TrainingPair(0, 1, 0, 0, 2)))
        assertArrayEquals(doubleArrayOf(0.5 - 0.1 * 4 / (4 + 1e-8)), shared, 1e-12)
        assertArrayEquals(doubleArrayOf(0.2 + 0.1 / (1 + 1e-8)), model.entityVec[1], 1e-12)
        assertArrayEquals(doubleArrayOf(2.0 + 0.1 / (1 + 1e-8)), model.entityVec[2], 1e-12)
    }

    @Test
    fun allModelsTrainAndTransUVariantsPreserveSharedRows() {
        val params = temporaryFolder.newFile("adam.properties")
        params.writeText(
            """
            n=3
            rate=0.01
            method=0
            margin=10
            l1Flag=false
            nbatches=1
            nepoch=2
            optimizer=adam
            transr.pretrainEpochs=1
            """.trimIndent(),
        )
        val factories: List<(String) -> Embedding> =
            listOf(::TransE, ::TransR, ::TransH, ::ComplEx, ::TransU, ::TransUTransR, ::TransUTransH, ::TransUComplEx)
        for ((index, factory) in factories.withIndex()) {
            val shared = index >= 4
            val model = factory(params.path)
            val entities = listOf("A", "B", "r")
            val relations = listOf("r", "s")
            model.prepare(entities, relations, listOf(Triple("A", "B", "r"), Triple("r", "A", "s"))).run()
            assertTrue(model.entityVec.all { row -> row.all { it.isFinite() } })
            val predictions = model.predictTail0("A", "r")
            assertEquals(entities.toSet(), predictions.keys)
            assertTrue(predictions.values.all { it.isFinite() })

            val saved = temporaryFolder.newFile()
            model.saveVectors(saved.path)
            ObjectInputStream(saved.inputStream()).use { input ->
                val entityVectors = input.readObject() as Array<*>
                val relationVectors = input.readObject() as Array<*>
                assertEquals(shared, entityVectors[model.entity2id.getValue("r")] === relationVectors[model.relation2id.getValue("r")])
            }
            val restored = factory(params.path)
            restored.loadVectors(saved.path)
            assertEquals(predictions, restored.predictTail0("A", "r"))
        }
    }
}
