package com.fujitsu.labs.transe

import org.junit.Assert.assertArrayEquals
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

            val saved = temporaryFolder.newFile()
            model.saveVectors(saved.path)
            val restored = TransUTransH(parameters(!l1))
            restored.loadVectors(saved.path)
            assertEquals(model.predictTail0("A", "r"), restored.predictTail0("A", "r"))
            assertEquals(model.predictHead0("r", "B"), restored.predictHead0("r", "B"))
            assertEquals(model.predictRelation0("A", "B"), restored.predictRelation0("A", "B"))
            assertEquals(!l1, restored.classify("A", "r", "B", 0.5))
            restored.saveVectors(saved.path)
            val reloaded = TransUTransH(parameters(!l1))
            reloaded.loadVectors(saved.path)
            assertEquals(expected, reloaded.predictTail0("A", "r").getValue("B"), 1e-12)
        }
    }

    @Test
    fun sharedTranslationsAndNormalsSurviveTrainingAndPersistence() {
        val params = parameters(true)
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
            assertEquals("TransUTransH:3", it.readObject())
            val normals = it.readObject() as Array<*>
            assertFalse(it.readBoolean())
            for (id in relationVectors.indices) {
                val normal = normals[id] as DoubleArray
                assertEquals(1.0, sqrt(normal.sumOf { v -> v * v }), 1e-12)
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

    @Test
    fun invalidTrainingParametersAreRejectedBeforeInitialization() {
        for ((key, values) in mapOf(
            "n" to listOf("1"),
            "rate" to listOf("NaN", "Infinity", "-Infinity", "-0.1", "0.0"),
            "margin" to listOf("NaN", "Infinity", "-Infinity", "-0.1"),
            "nepoch" to listOf("-1"),
        )) {
            for (value in values) {
                val file = java.io.File(parameters(true))
                file.appendText("\n$key=$value\n")
                assertThrows("$key=$value", IllegalArgumentException::class.java) { TransUTransH(file.path) }
            }
        }
    }

    @Test
    fun sharedBatchGradientMatchesFullObjective() {
        val model = TransUTransH(parameters(true))
        val entities =
            arrayOf(
                doubleArrayOf(0.2, 0.3, 0.4),
                doubleArrayOf(-0.1, 0.1, 0.4),
                doubleArrayOf(0.1, -0.2, -0.2),
                doubleArrayOf(1.2, 0.3, 0.4),
            )
        val relations = arrayOf(entities[0], entities[3])
        val normals = arrayOf(doubleArrayOf(0.0, 0.0, 1.0), doubleArrayOf(1.0, 0.0, 0.0))
        val parameters = entities.toList() + normals.toList()
        val pairs = listOf(TransH.TrainingPair(0, 1, 0, 0, 0), TransH.TrainingPair(1, 2, 0, 1, 0))

        fun distance(
            h: Int,
            t: Int,
            r: Int,
        ): Double = TransH.residual(entities[h], entities[t], relations[r], normals[r]).sumOf { it * it }

        fun loss(): Double {
            val ranking = pairs.sumOf { (h, t, r, nh, nt) -> maxOf(0.0, 2.0 + distance(h, t, r) - distance(nh, nt, r)) }
            val scale = entities.sumOf { entity -> maxOf(0.0, entity.sumOf { it * it } - 1.0) }
            val orthogonal =
                relations.indices.sumOf { r ->
                    val projection = relations[r].indices.sumOf { i -> relations[r][i] * normals[r][i] }
                    maxOf(0.0, projection * projection / relations[r].sumOf { it * it } - 0.0001)
                }
            return ranking + 0.25 * (scale + orthogonal)
        }

        val originalLoss = loss()
        val expected =
            parameters.map { parameter ->
                DoubleArray(parameter.size) { i ->
                    val old = parameter[i]
                    val step = 1e-6
                    parameter[i] = old + step
                    val above = loss()
                    parameter[i] = old - step
                    val below = loss()
                    parameter[i] = old
                    old - 0.01 * (above - below) / (2 * step)
                }
            }
        for (normal in expected.takeLast(normals.size)) {
            val length = sqrt(normal.sumOf { it * it })
            for (i in normal.indices) normal[i] /= length
        }
        Embedding::class.java.getDeclaredField("relationVec").apply { isAccessible = true }.set(model, relations)
        TransH::class.java.getDeclaredField("trainingEntities").apply { isAccessible = true }.set(model, entities)
        TransH::class.java.getDeclaredField("normals").apply { isAccessible = true }.set(model, normals)
        model.updateBatch(pairs)
        val actualLoss = Embedding::class.java.getDeclaredField("res").apply { isAccessible = true }.getDouble(model)
        assertEquals(originalLoss, actualLoss, 1e-12)
        for ((expectedVector, actual) in expected.zip(parameters)) {
            assertArrayEquals(expectedVector, actual, 1e-8)
        }
    }
}
