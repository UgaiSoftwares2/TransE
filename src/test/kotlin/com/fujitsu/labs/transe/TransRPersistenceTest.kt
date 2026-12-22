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
