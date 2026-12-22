package com.fujitsu.labs.transe

import org.junit.Assert.assertEquals
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ObjectInputStream
import java.io.ObjectOutputStream
import kotlin.math.sqrt

class TransEGpuPredictionTest {
    @get:Rule
    val temporaryFolder = TemporaryFolder()

    @Test
    fun batchedPredictionMatchesScalarDistancesAcrossBlockBoundary() {
        val entities = Array(8193) { i -> doubleArrayOf((i % 17) / 16.0, (i % 13) / 8.0) }
        val relations = Array(3) { i -> doubleArrayOf(i / 4.0, -i / 8.0) }
        val file = temporaryFolder.newFile("vectors.bin")
        ObjectOutputStream(file.outputStream()).use { output ->
            output.writeObject(entities)
            output.writeObject(relations)
            output.writeObject(entities.indices.associateWith { "e$it" })
            output.writeObject(relations.indices.associateWith { "r$it" })
        }
        val params = temporaryFolder.newFile("prediction.properties")
        params.writeText("n=2\nrate=0.001\nmethod=0\nmargin=1\nl1Flag=false\nnbatches=1\nnepoch=0\n")
        val model = TransE(params.path)
        model.loadVectors(file.path)
        fun distance(head: Int, tail: Int, relation: Int): Double = sqrt(entities[head].indices.sumOf { column ->
            val residual = entities[head][column] + relations[relation][column] - entities[tail][column]
            residual * residual
        })
        val tails = model.predictTail0("e42", "r2")
        val heads = model.predictHead0("r2", "e8192")
        val predicates = model.predictRelation0("e42", "e8192")
        assertEquals(entities.size, tails.size)
        assertEquals(entities.size, heads.size)
        for (i in entities.indices) {
            assertEquals(distance(42, i, 2), tails.getValue("e$i"), 1e-10)
            assertEquals(distance(i, 8192, 2), heads.getValue("e$i"), 1e-10)
        }
        for (i in relations.indices) assertEquals(distance(42, 8192, i), predicates.getValue("r$i"), 1e-10)
    }

    @Test
    fun gpuInitializationWithoutEpochsPreservesTransUModelFormatAndAliases() {
        val params = temporaryFolder.newFile("params.properties")
        params.writeText("n=3\nrate=0.001\nmethod=0\nmargin=1.0\nl1Flag=true\nnbatches=100\nnepoch=0\ntranse.precision=float32\n")
        val model = TransU(params.path)
        model.prepare(listOf("A", "r"), listOf("r", "predicateOnly"), emptyList()).run()
        assertTrue(model.entityVec.any { it.any { value -> value != 0.0 } })
        val saved = temporaryFolder.newFile("transu.bin")
        model.saveVectors(saved.path)
        ObjectInputStream(saved.inputStream()).use {
            val entities = it.readObject() as Array<*>
            val relations = it.readObject() as Array<*>
            assertSame(entities[model.entity2id.getValue("r")], relations[model.relation2id.getValue("r")])
        }
        val restored = TransU(params.path)
        restored.loadVectors(saved.path)
        assertEquals(model.predictTail0("A", "r"), restored.predictTail0("A", "r"))
    }
}
