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
import java.io.ObjectInputStream
import java.io.ObjectOutputStream

class TransHAlgorithmTest {
    @get:Rule
    val temporaryFolder = TemporaryFolder()

    @Test
    fun rejectsOneDimensionalHyperplanes() {
        val params = temporaryFolder.newFile("invalid.properties")
        params.writeText("n=1\nrate=0.01\nmethod=1\nmargin=10.0\nl1Flag=true\nnbatches=1\nnepoch=1\n")
        assertThrows(IllegalArgumentException::class.java) { TransH(params.path) }

        val file = temporaryFolder.newFile("invalid.bin")
        ObjectOutputStream(file.outputStream()).use {
            it.writeObject(arrayOf(doubleArrayOf(0.0), doubleArrayOf(1.0)))
            it.writeObject(arrayOf(doubleArrayOf(0.0)))
            it.writeObject(mapOf(0 to "A", 1 to "B"))
            it.writeObject(mapOf(0 to "r"))
            it.writeObject("TransH:1")
            it.writeObject(arrayOf(doubleArrayOf(1.0)))
        }
        assertThrows(IOException::class.java) { TransH().loadVectors(file.path) }
    }

    @Test
    fun scoresAllRolesUsingTheRelationsOwnHyperplane() {
        val file = temporaryFolder.newFile("known.bin")
        writeKnownModel(file)
        val model = TransH()
        model.loadVectors(file.path)
        // A=(0,0), B=(1,2), C=(0,2); r projects onto the y-axis and translates by (0,2).
        assertEquals(0.0, model.predictTail0("A", "r").getValue("B"), 0.0)
        assertEquals(0.0, model.predictTail0("A", "r").getValue("C"), 0.0)
        assertEquals(4.0, model.predictTail0("A", "r").getValue("A"), 0.0)
        assertEquals(0.0, model.predictHead0("r", "B").getValue("A"), 0.0)
        // s projects onto the x-axis and translates by (2,0).
        assertEquals(1.0, model.predictRelation0("A", "B").getValue("s"), 0.0)
        assertEquals("r", model.predictRelation0("A", "B").keys.first())
        assertTrue(model.classify("A", "r", "B", 0.1))
        assertFalse(model.classify("A", "s", "B", 0.1))
        assertEquals(setOf("B", "C"), model.predictTail("A", "r", 0.1).keys)
        assertTrue(model.predictHead0("unknown", "B").isEmpty())
        assertFalse(model.classify("unknown", "r", "B", 1.0))

        val copy = temporaryFolder.newFile("copy.bin")
        model.saveVectors(copy.path)
        val restored = TransH()
        restored.loadVectors(copy.path)
        assertEquals(model.predictTail0("A", "r"), restored.predictTail0("A", "r"))
        assertEquals(model.predictHead0("r", "B"), restored.predictHead0("r", "B"))
        assertEquals(model.predictRelation0("A", "B"), restored.predictRelation0("A", "B"))
        assertThrows(IOException::class.java) { TransE().loadVectors(copy.path) }
        writeKnownModel(file, doubleArrayOf(2.0, 0.0))
        assertThrows(IOException::class.java) { restored.loadVectors(file.path) }
        assertEquals(0.0, restored.predictTail0("A", "r").getValue("B"), 0.0)
        writeKnownModel(file, format = "TransR:1")
        assertThrows(IOException::class.java) { restored.loadVectors(file.path) }
    }

    @Test
    fun analyticalScoreGradientMatchesFiniteDifferences() {
        val head = doubleArrayOf(0.2, 0.7)
        val tail = doubleArrayOf(-0.4, 0.3)
        val translation = doubleArrayOf(0.1, -0.2)
        val normal = doubleArrayOf(0.6, 0.8)
        val parameters = listOf(head, tail, translation, normal)
        val gradients = List(4) { DoubleArray(2) }
        val residual = TransH.residual(head, tail, translation, normal)
        TransH.accumulateScoreGradient(head, tail, normal, residual, 1.0, gradients[0], gradients[1], gradients[2], gradients[3])
        checkFiniteDifferences(parameters, gradients) {
            TransH.residual(head, tail, translation, normal).sumOf { it * it }
        }
    }

    @Test
    fun orthogonalityPenaltyGradientMatchesFiniteDifferences() {
        val translation = doubleArrayOf(0.3, 0.5)
        val normal = doubleArrayOf(0.6, 0.8)
        val gradients = List(2) { DoubleArray(2) }
        val weight = 0.25
        val epsilon = 0.01
        TransH.accumulateOrthogonalityGradient(translation, normal, epsilon, weight, gradients[0], gradients[1])
        checkFiniteDifferences(listOf(translation, normal), gradients) {
            val projection = translation.indices.sumOf { translation[it] * normal[it] }
            weight * maxOf(0.0, projection * projection / translation.sumOf { it * it } - epsilon * epsilon)
        }
    }

    @Test(timeout = 10000)
    fun smallAndDenseGraphsTrainAndModelCanBeReused() {
        val params = temporaryFolder.newFile("params.properties")
        params.writeText("n=3\nrate=0.01\nmethod=1\nmargin=10.0\nl1Flag=true\nnbatches=100\nnepoch=3\n")
        val model = TransH(params.path)
        model.prepare(listOf("A", "B", "C"), listOf("r", "unused"), listOf(Triple("A", "B", "r"))).run()
        val loss =
            Embedding::class.java
                .getDeclaredField("res")
                .apply { isAccessible = true }
                .getDouble(model)
        assertTrue(loss > 0.0)
        assertEquals(setOf("A", "B", "C"), model.predictTail0("A", "r").keys)
        assertTrue(model.predictRelation0("A", "B").values.all { it.isFinite() })
        val file = temporaryFolder.newFile("trained.bin")
        model.saveVectors(file.path)
        ObjectInputStream(file.inputStream()).use {
            repeat(4) { _ -> it.readObject() }
            assertEquals("TransH:1", it.readObject())
            val normals = it.readObject() as Array<*>
            for (row in normals) {
                assertEquals(1.0, (row as DoubleArray).sumOf { value -> value * value }, 1e-10)
            }
        }
        val restored = TransH()
        restored.loadVectors(file.path)
        assertEquals(model.predictTail0("A", "r"), restored.predictTail0("A", "r"))
        model.prepare(listOf("D"), listOf("s"), listOf(Triple("D", "D", "s"))).run()
        assertEquals(setOf("D"), model.predictTail0("D", "s").keys)
        assertTrue(model.predictTail0("D", "s").values.all { it.isFinite() })
        assertTrue(model.predictTail0("A", "r").isEmpty())
    }

    private fun checkFiniteDifferences(
        parameters: List<DoubleArray>,
        gradients: List<DoubleArray>,
        loss: () -> Double,
    ) {
        val step = 1e-6
        for ((parameter, gradient) in parameters.zip(gradients)) {
            for (i in parameter.indices) {
                val value = parameter[i]
                parameter[i] = value + step
                val above = loss()
                parameter[i] = value - step
                val below = loss()
                parameter[i] = value
                assertEquals((above - below) / (2 * step), gradient[i], 1e-7)
            }
        }
    }

    private fun writeKnownModel(
        file: File,
        normal: DoubleArray = doubleArrayOf(1.0, 0.0),
        format: String = "TransH:1",
    ) {
        ObjectOutputStream(file.outputStream()).use {
            it.writeObject(arrayOf(doubleArrayOf(0.0, 0.0), doubleArrayOf(1.0, 2.0), doubleArrayOf(0.0, 2.0)))
            it.writeObject(arrayOf(doubleArrayOf(0.0, 2.0), doubleArrayOf(2.0, 0.0)))
            it.writeObject(mapOf(0 to "A", 1 to "B", 2 to "C"))
            it.writeObject(mapOf(0 to "r", 1 to "s"))
            it.writeObject(format)
            it.writeObject(arrayOf(normal, doubleArrayOf(0.0, 1.0)))
        }
    }
}
