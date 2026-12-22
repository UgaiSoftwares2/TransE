package com.fujitsu.labs.transe

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.IOException
import java.io.ObjectInputStream

class TransUTransRTest {
    @get:Rule
    val temporaryFolder = TemporaryFolder()

    @Test
    fun sharedVectorsAndProjectionMatricesSurviveTrainingAndPersistence() {
        val params = temporaryFolder.newFile("params.properties")
        params.writeText(
            """
            n=3
            rate=0.001
            method=0
            margin=2.0
            l1Flag=false
            nbatches=100
            nepoch=20
            transr.precision=float32
            """.trimIndent(),
        )
        val entities = listOf("A", "B", "r", "s")
        val relations = listOf("r", "s", "translation")
        val triples = listOf(Triple("A", "B", "r"), Triple("r", "s", "translation"), Triple("s", "B", "s"))
        val model = TransUTransR(params.path)
        model.prepare(entities, relations, triples).run()

        assertEquals(entities.toSet(), model.predictTail0("A", "r").keys)
        assertEquals(entities.toSet(), model.predictHead0("translation", "s").keys)
        assertEquals(relations.toSet(), model.predictRelation0("r", "s").keys)
        val matrices = model.getRelationMatrixMap()
        assertTrue(
            matrices.values.any { matrix ->
                (0 until 3).any { i ->
                    (0 until 3).any { j ->
                        matrix.getDouble(i, j) != if (i == j) 1.0 else 0.0
                    }
                }
            },
        )

        val file = temporaryFolder.newFile("transu.bin")
        model.saveVectors(file.path)
        ObjectInputStream(file.inputStream()).use {
            val entityVectors = it.readObject() as Array<*>
            val relationVectors = it.readObject() as Array<*>
            for (name in listOf("r", "s")) {
                assertTrue(entityVectors[model.entity2id.getValue(name)] === relationVectors[model.relation2id.getValue(name)])
            }
        }

        val restored = TransUTransR(params.path)
        restored.loadVectors(file.path)
        assertEquals(model.entity2id, restored.entity2id)
        assertEquals(model.relation2id, restored.relation2id)
        assertEquals(model.predictTail0("A", "r"), restored.predictTail0("A", "r"))
        assertEquals(model.predictHead0("translation", "s"), restored.predictHead0("translation", "s"))
        assertEquals(model.predictRelation0("r", "s"), restored.predictRelation0("r", "s"))
        val distance = restored.predictTail0("A", "r").getValue("B")
        assertTrue(restored.classify("A", "r", "B", distance + 1e-6))
        assertFalse(restored.classify("A", "r", "B", distance - 1e-6))
        assertThrows(IOException::class.java) { TransR().loadVectors(file.path) }
    }

    @Test
    fun sharedBatchGradientMatchesFiniteDifference() {
        val params = temporaryFolder.newFile("gradient.properties")
        params.writeText("n=1\nrate=0.01\nmethod=0\nmargin=10.0\nl1Flag=false\nnbatches=1\nnepoch=1\n")
        val model = TransUTransR(params.path)
        val shared = doubleArrayOf(0.3)
        val other = doubleArrayOf(0.7)
        val matrix = arrayOf(arrayOf(doubleArrayOf(0.5)))
        val entities = arrayOf(shared, other)
        model.entityVec = entities
        Embedding::class.java.getDeclaredField("relationVec").apply { isAccessible = true }.set(model, arrayOf(shared))
        TransR::class.java.getDeclaredField("trainingEntities").apply { isAccessible = true }.set(model, entities)
        TransR::class.java.getDeclaredField("a").apply { isAccessible = true }.set(model, matrix)
        TransR::class.java.getDeclaredField("m").apply { isAccessible = true }.setInt(model, 1)

        fun loss(
            x: Double,
            y: Double,
            projection: Double,
        ): Double {
            val negative = x + (x - y) * projection
            val secondPositive = x + (y - x) * projection
            return 20.0 + x * x - negative * negative + secondPositive * secondPositive - x * x
        }
        val epsilon = 1e-6
        val dx = (loss(0.3 + epsilon, 0.7, 0.5) - loss(0.3 - epsilon, 0.7, 0.5)) / (2 * epsilon)
        val dy = (loss(0.3, 0.7 + epsilon, 0.5) - loss(0.3, 0.7 - epsilon, 0.5)) / (2 * epsilon)
        val da = (loss(0.3, 0.7, 0.5 + epsilon) - loss(0.3, 0.7, 0.5 - epsilon)) / (2 * epsilon)
        model.updateBatch(listOf(TransR.TrainingPair(0, 0, 0, 0, 1), TransR.TrainingPair(1, 0, 0, 1, 1)))
        assertEquals(0.3 - 0.01 * dx, shared[0], 1e-8)
        assertEquals(0.7 - 0.01 * dy, other[0], 1e-8)
        assertEquals(0.5 - 0.01 * da, matrix[0][0][0], 1e-8)
    }

    @Test
    fun ordinaryTransRTrainsSmallGraphWithUnusedRelation() {
        val params = temporaryFolder.newFile("small.properties")
        params.writeText("n=2\nrate=0.001\nmethod=1\nmargin=10.0\nl1Flag=false\nnbatches=100\nnepoch=1\n")
        val model = TransR(params.path)
        model.prepare(listOf("A", "B", "C"), listOf("r", "unused"), listOf(Triple("A", "B", "r"))).run()
        val loss = Embedding::class.java.getDeclaredField("res").apply { isAccessible = true }.getDouble(model)
        assertTrue(loss > 0.0)
        assertTrue(model.predictRelation0("A", "B").values.all { it.isFinite() })
        for (field in listOf("leftMean", "rightMean", "leftVar", "rightVar")) {
            val values = TransR::class.java.getDeclaredField(field).apply { isAccessible = true }.get(model) as Map<*, *>
            assertTrue(values.values.all { (it as Double).isFinite() })
        }
    }

    @Test
    fun initializesGpuModelEvenWithoutTrainingEpochs() {
        val params = temporaryFolder.newFile("initialize.properties")
        params.writeText("n=3\nrate=0.001\nmethod=0\nmargin=1.0\nl1Flag=true\nnbatches=100\nnepoch=0\ntransr.precision=float32\n")
        val model = TransUTransR(params.path)
        model.prepare(listOf("A", "r"), listOf("r", "unused"), emptyList()).run()
        assertTrue(model.entityVec.any { row -> row.any { it != 0.0 } })
        for (matrix in model.getRelationMatrixMap().values) {
            for (i in 0 until 3) for (j in 0 until 3) assertEquals(if (i == j) 1.0 else 0.0, matrix.getDouble(i, j), 0.0)
        }
        val saved = temporaryFolder.newFile("initialized.bin")
        model.saveVectors(saved.path)
        val restored = TransUTransR(params.path)
        restored.loadVectors(saved.path)
        assertEquals(model.predictTail0("A", "r"), restored.predictTail0("A", "r"))
        ObjectInputStream(saved.inputStream()).use {
            val entities = it.readObject() as Array<*>
            val relations = it.readObject() as Array<*>
            assertTrue(entities[model.entity2id.getValue("r")] === relations[model.relation2id.getValue("r")])
        }
    }
}
