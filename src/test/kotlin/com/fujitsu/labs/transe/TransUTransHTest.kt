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
import java.io.ObjectOutputStream
import kotlin.math.sqrt

class TransUTransHTest {
    @get:Rule
    val temporaryFolder = TemporaryFolder()

    private fun parameters(l1: Boolean): String =
        temporaryFolder.newFile().apply {
            writeText(
                """
                n=3
                rate=0.01
                method=1
                margin=2.0
                l1Flag=$l1
                nbatches=100
                nepoch=20
                """.trimIndent(),
            )
        }.path

    @Test
    fun scoresUseRelationHyperplanes() {
        val file = temporaryFolder.newFile()
        ObjectOutputStream(file.outputStream()).use {
            it.writeObject(arrayOf(doubleArrayOf(0.0, 0.0, 1.0), doubleArrayOf(0.2, 0.3, -1.0)))
            it.writeObject(arrayOf(doubleArrayOf(0.5, 0.7, 0.0), doubleArrayOf(0.0, 0.0, 0.0)))
            it.writeObject(mapOf(0 to "A", 1 to "B"))
            it.writeObject(mapOf(0 to "r", 1 to "s"))
            it.writeObject("TransUTransH:1")
            it.writeObject(arrayOf(doubleArrayOf(0.0, 0.0, 1.0), doubleArrayOf(1.0, 0.0, 0.0)))
        }
        for (l1 in listOf(true, false)) {
            val model = TransUTransH(parameters(l1))
            model.loadVectors(file.path)
            val expected = if (l1) 0.7 else 0.25
            assertEquals(expected, model.predictTail0("A", "r").getValue("B"), 1e-12)
            assertEquals(expected, model.predictHead0("r", "B").getValue("A"), 1e-12)
            assertEquals(expected, model.predictRelation0("A", "B").getValue("r"), 1e-12)
            assertTrue(model.classify("A", "r", "B", expected + 1e-6))
            assertFalse(model.classify("A", "r", "B", expected - 1e-6))
            assertEquals("r", model.predictRelation0("A", "B").keys.first())
        }
    }

    @Test
    fun sharedTranslationsAndNormalsSurviveTrainingAndPersistence() {
        val params = parameters(false)
        val entities = listOf("A", "B", "r", "s")
        val relations = listOf("r", "s", "p")
        val triples = listOf(Triple("A", "B", "r"), Triple("r", "s", "p"), Triple("s", "B", "s"))
        val model = TransUTransH(params)
        model.prepare(entities, relations, triples).run()
        val file = temporaryFolder.newFile()
        model.saveVectors(file.path)
        ObjectInputStream(file.inputStream()).use {
            val entityVectors = it.readObject() as Array<*>
            val relationVectors = it.readObject() as Array<*>
            for (name in listOf("r", "s")) {
                assertTrue(entityVectors[model.entity2id.getValue(name)] === relationVectors[model.relation2id.getValue(name)])
            }
            it.readObject()
            it.readObject()
            assertEquals("TransUTransH:1", it.readObject())
            val normals = it.readObject() as Array<*>
            for (id in relationVectors.indices) {
                val translation = relationVectors[id] as DoubleArray
                val normal = normals[id] as DoubleArray
                assertEquals(1.0, sqrt(normal.sumOf { v -> v * v }), 1e-12)
                assertEquals(0.0, normal.indices.sumOf { i -> normal[i] * translation[i] }, 1e-12)
            }
        }
        val restored = TransUTransH(params)
        restored.loadVectors(file.path)
        assertEquals(entities.toSet(), restored.predictTail0("A", "r").keys)
        assertEquals(relations.toSet(), restored.predictRelation0("r", "s").keys)
        assertEquals(model.predictTail0("A", "r"), restored.predictTail0("A", "r"))
        assertEquals(model.predictHead0("p", "s"), restored.predictHead0("p", "s"))
        assertEquals(model.predictRelation0("r", "s"), restored.predictRelation0("r", "s"))
        assertThrows(IOException::class.java) { TransH(params).loadVectors(file.path) }
    }
}
