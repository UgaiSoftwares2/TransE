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
}
