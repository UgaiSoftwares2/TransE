package com.fujitsu.labs.transe

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.io.IOException
import java.io.ObjectOutputStream

class TransRPersistenceTest {
    @get:Rule
    val temporaryFolder = TemporaryFolder()

    @Test
    fun roundTripPreservesTrainedModel() {
        val params = temporaryFolder.newFile("params.properties")
        params.writeText(
            """
            n=2
            rate=0.001
            method=0
            margin=1.0
            l1Flag=false
            nbatches=1
            nepoch=5
            """.trimIndent(),
        )
        val model = TransR(params.path)
        model.prepare(
            listOf("A", "B", "C"),
            listOf("r", "s"),
            listOf(Triple("A", "B", "r"), Triple("B", "C", "s")),
        ).run()
        val file = temporaryFolder.newFile("transr.bin")
        model.saveVectors(file.path)

        val restored = TransR(params.path)
        restored.loadVectors(file.path)
        assertEquals(model.entity2id, restored.entity2id)
        assertEquals(model.relation2id, restored.relation2id)
        for (relation in model.relation2id.keys) {
            val originalMatrix = model.getRelationMatrixMap().getValue(relation)
            val restoredMatrix = restored.getRelationMatrixMap().getValue(relation)
            assertEquals(0.0, originalMatrix.distance2(restoredMatrix), 0.0)
        }
        assertEquals(model.predictTail0("A", "r"), restored.predictTail0("A", "r"))
        assertEquals(model.predictHead0("r", "B"), restored.predictHead0("r", "B"))
        assertEquals(model.predictRelation0("A", "B"), restored.predictRelation0("A", "B"))
        assertEquals(model.classify("A", "r", "B", 0.5), restored.classify("A", "r", "B", 0.5))
    }

    @Test
    fun classificationUsesProjectedTailAndReloadClearsCaches() {
        val file = temporaryFolder.newFile("projection.bin")
        writeVectorFile(file, arrayOf(arrayOf(doubleArrayOf(2.0, 0.0), doubleArrayOf(0.0, 2.0))))
        val model = TransR()
        model.loadVectors(file.path)

        // h=(0,0), t=(1,0), r=(2,0), M=2I gives hM+r=tM.
        assertEquals(0.0, model.predictTail0("A", "r").getValue("B"), 0.0)
        assertTrue(model.classify("A", "r", "B", 0.5))
        assertFalse(model.classify("A", "r", "B", 0.0))

        writeVectorFile(file, arrayOf(arrayOf(doubleArrayOf(1.0, 0.0), doubleArrayOf(0.0, 1.0))))
        model.loadVectors(file.path)
        assertEquals(1.0, model.predictTail0("A", "r").getValue("B"), 1e-6)
        assertFalse(model.classify("A", "r", "B", 0.5))
    }

    @Test
    fun rectangularMatricesUseConfiguredTrainingDistanceForEveryPrediction() {
        val file = temporaryFolder.newFile("rectangular.bin")
        writeVectorFile(
            file,
            arrayOf(arrayOf(doubleArrayOf(1.0, 1.0, 0.0), doubleArrayOf(0.0, 0.0, 1.0))),
            relations = arrayOf(doubleArrayOf(2.0, 3.0, 0.0)),
        )
        for (l1 in listOf(true, false)) {
            val params = temporaryFolder.newFile("rectangular-$l1.properties")
            params.writeText("n=2\ntransr.relationDimension=3\nrate=0.001\nmethod=0\nmargin=1\nl1Flag=$l1\nnbatches=1\nnepoch=0\n")
            val model = TransR(params.path)
            model.loadVectors(file.path)
            val expected = if (l1) 3.0 else 5.0
            assertEquals(expected, model.predictTail0("A", "r").getValue("B"), 1e-6)
            assertEquals(expected, model.predictHead0("r", "B").getValue("A"), 1e-6)
            assertEquals(expected, model.predictRelation0("A", "B").getValue("r"), 1e-6)
            assertEquals(l1, model.classify("A", "r", "B", 4.0))
            assertThrows(IllegalArgumentException::class.java) { TransUTransR(params.path) }
        }
    }

    @Test
    fun trainingSupportsRectangularMatricesAndBoundsObservedProjections() {
        val params = temporaryFolder.newFile("rectangular-training.properties")
        params.writeText(
            "n=2\ntransr.relationDimension=3\ntransr.pretrainEpochs=2\ntransr.batchSize=2\n" +
                "rate=0.1\nmethod=1\nmargin=10\nl1Flag=false\nnbatches=1\nnepoch=3\n",
        )
        val entities = listOf("A", "B", "C")
        val relations = listOf("r", "s")
        val triples = listOf(Triple("A", "B", "r"), Triple("B", "C", "r"), Triple("C", "A", "s"))
        val model = TransR(params.path)
        model.prepare(entities, relations, triples).run()
        val matrices = model.getRelationMatrixMap()
        for (matrix in matrices.values) {
            assertEquals(2, matrix.rows())
            assertEquals(3, matrix.columns())
        }
        assertTrue(matrices.values.any { matrix -> (0 until 2).any { row -> matrix.getDouble(row, 2) != 0.0 } })
        assertTrue(model.entityVec.all { row -> row.sumOf { it * it } <= 1.0 + 1e-10 })
        for ((h, t, r) in triples) {
            val matrix = matrices.getValue(r)
            for (id in listOf(h, t)) {
                val vec = model.entityVec[model.entity2id.getValue(id)]
                val normSquared =
                    (0 until 3).sumOf { column ->
                        val value = vec.indices.sumOf { row -> vec[row] * matrix.getDouble(row, column) }
                        value * value
                    }
                // ND4J may convert matrices to single precision during scoring.
                assertTrue(normSquared <= 1.0 + 1e-6)
            }
        }
        val file = temporaryFolder.newFile("rectangular-trained.bin")
        model.saveVectors(file.path)
        val restored = TransR(params.path)
        restored.loadVectors(file.path)
        assertEquals(model.predictTail0("A", "r"), restored.predictTail0("A", "r"))
        assertEquals(model.predictHead0("s", "A"), restored.predictHead0("s", "A"))
    }

    @Test
    fun invalidAndLegacyFilesAreRejectedWithoutChangingLoadedModel() {
        val file = temporaryFolder.newFile("projection.bin")
        writeVectorFile(file, arrayOf(arrayOf(doubleArrayOf(2.0, 0.0), doubleArrayOf(0.0, 2.0))))
        val model = TransR()
        model.loadVectors(file.path)
        assertThrows(IOException::class.java) { TransE().loadVectors(file.path) }

        writeVectorFile(file, null)
        val missing = assertThrows(IOException::class.java) { model.loadVectors(file.path) }
        assertTrue(missing.message.orEmpty().contains("projection matrices are missing"))
        assertTrue(model.classify("A", "r", "B", 0.5))

        // The legacy four-object format is still readable by vector-only models.
        val transE = TransE()
        transE.loadVectors(file.path)
        assertEquals(setOf("A", "B"), transE.predictTail0("A", "r").keys)

        writeVectorFile(file, arrayOf(arrayOf(doubleArrayOf(2.0))))
        val invalid = assertThrows(IOException::class.java) { model.loadVectors(file.path) }
        assertTrue(invalid.message.orEmpty().contains("dimensions"))
        assertTrue(model.classify("A", "r", "B", 0.5))
    }

    private fun writeVectorFile(
        file: File,
        matrices: Any?,
        entityIds: Map<*, *> = mapOf(0 to "A", 1 to "B"),
        relationIds: Map<*, *> = mapOf(0 to "r"),
        entities: Array<DoubleArray?> = arrayOf(doubleArrayOf(0.0, 0.0), doubleArrayOf(1.0, 0.0)),
        relations: Array<DoubleArray?> = arrayOf(doubleArrayOf(2.0, 0.0)),
    ) {
        ObjectOutputStream(file.outputStream()).use { output ->
            output.writeObject(entities)
            output.writeObject(relations)
            output.writeObject(entityIds)
            output.writeObject(relationIds)
            if (matrices != null) {
                output.writeObject("TransR:1")
                output.writeObject(matrices)
            }
        }
    }

    @Test
    fun invalidIdentifiersAreRejectedWithoutChangingLoadedModel() {
        val file = temporaryFolder.newFile("identifiers.bin")
        val original = arrayOf(arrayOf(doubleArrayOf(2.0, 0.0), doubleArrayOf(0.0, 2.0)))
        val replacement = arrayOf(arrayOf(doubleArrayOf(1.0, 0.0), doubleArrayOf(0.0, 1.0)))
        writeVectorFile(file, original)
        val model = TransR()
        model.loadVectors(file.path)
        val predictions = model.predictTail0("A", "r")
        val matrices = model.getRelationMatrixMap()

        for (ids in listOf(mapOf(4 to "r"), mapOf("wrong" to "r"), mapOf(0 to 1), mapOf(0 to null), emptyMap<Any, Any>())) {
            writeVectorFile(file, replacement, relationIds = ids)
            assertThrows(IOException::class.java) { model.loadVectors(file.path) }
        }
        for (ids in listOf(mapOf(0 to "A", 2 to "B"), mapOf(0 to "A", 1 to "A"), mapOf(0 to "A"))) {
            writeVectorFile(file, replacement, entityIds = ids)
            assertThrows(IOException::class.java) { model.loadVectors(file.path) }
        }
        assertEquals(mapOf("A" to 0, "B" to 1), model.entity2id)
        assertEquals(mapOf("r" to 0), model.relation2id)
        assertEquals(matrices, model.getRelationMatrixMap())
        assertEquals(predictions, model.predictTail0("A", "r"))
        assertTrue(model.classify("A", "r", "B", 0.5))
    }

    @Test
    fun nullVectorAndMatrixRowsAreRejectedWithoutChangingLoadedModel() {
        val file = temporaryFolder.newFile("null-rows.bin")
        val original = arrayOf(arrayOf(doubleArrayOf(2.0, 0.0), doubleArrayOf(0.0, 2.0)))
        writeVectorFile(file, original)
        val model = TransR()
        model.loadVectors(file.path)
        val predictions = model.predictTail0("A", "r")

        writeVectorFile(file, arrayOf<Array<DoubleArray>?>(null))
        assertThrows(IOException::class.java) { model.loadVectors(file.path) }
        writeVectorFile(file, arrayOf(arrayOf(null, doubleArrayOf(0.0, 1.0))))
        assertThrows(IOException::class.java) { model.loadVectors(file.path) }
        writeVectorFile(file, original, entities = arrayOf(null, doubleArrayOf(1.0, 0.0)))
        assertThrows(IOException::class.java) { model.loadVectors(file.path) }
        writeVectorFile(file, original, relations = arrayOf(null))
        assertThrows(IOException::class.java) { model.loadVectors(file.path) }
        assertEquals(predictions, model.predictTail0("A", "r"))
        assertTrue(model.classify("A", "r", "B", 0.5))
    }
}
