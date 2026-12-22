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
        matrices: Array<Array<DoubleArray>>?,
    ) {
        ObjectOutputStream(file.outputStream()).use { output ->
            output.writeObject(arrayOf(doubleArrayOf(0.0, 0.0), doubleArrayOf(1.0, 0.0)))
            output.writeObject(arrayOf(doubleArrayOf(2.0, 0.0)))
            output.writeObject(mutableMapOf(0 to "A", 1 to "B"))
            output.writeObject(mutableMapOf(0 to "r"))
            if (matrices != null) {
                output.writeObject("TransR:1")
                output.writeObject(matrices)
            }
        }
    }
}
