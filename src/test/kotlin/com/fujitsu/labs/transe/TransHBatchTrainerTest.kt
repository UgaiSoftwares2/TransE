package com.fujitsu.labs.transe

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test
import org.nd4j.linalg.api.buffer.DataType
import org.nd4j.linalg.factory.Nd4j
import kotlin.math.abs
import kotlin.math.sqrt

class TransHBatchTrainerTest {
    @Test
    fun batchedHyperplaneGradientsMatchFiniteDifferences() {
        for (shared in listOf(false, true)) {
            for (l1 in listOf(false)) {
                for (precision in listOf(DataType.DOUBLE, DataType.FLOAT)) {
                    val entities = arrayOf(
                        doubleArrayOf(0.2, 0.3, 0.0),
                        doubleArrayOf(0.0, 0.1, 0.4),
                        doubleArrayOf(0.1, -0.2, if (shared) -0.2 else -1.2),
                    )
                    val relations = if (shared) arrayOf(entities[0], entities[1]) else
                        arrayOf(doubleArrayOf(0.1, 0.2, 0.3), doubleArrayOf(0.2, 0.1, 0.4))
                    val normals = arrayOf(doubleArrayOf(0.0, 0.0, 1.0), doubleArrayOf(1.0, 0.0, 0.0))
                    val weight = 0.25
                    val epsilon = 0.01
                    val margin = 10.0
                    val rate = 0.01
                    val parameters = (entities.asList() + relations.asList() + normals.asList()).distinct()
                    fun dot(a: DoubleArray, b: DoubleArray) = a.indices.sumOf { a[it] * b[it] }
                    fun score(h: Int, t: Int, r: Int) =
                        TransH.residual(entities[h], entities[t], relations[r], normals[r])
                            .sumOf { if (l1) abs(it) else it * it }
                    fun objective(): Double {
                        val ranking = 2 * margin + score(0, 1, 0) - score(0, 2, 0) +
                            score(1, 2, 0) - score(0, 2, 0)
                        val entityPenalty = entities.sumOf { maxOf(0.0, dot(it, it) - 1.0) }
                        val relationPenalty = relations.indices.sumOf { r ->
                            val projection = dot(relations[r], normals[r])
                            maxOf(0.0, projection * projection / dot(relations[r], relations[r]) - epsilon * epsilon)
                        }
                        return ranking + weight * (entityPenalty + relationPenalty)
                    }
                    val expectedLoss = objective()
                    val step = rate
                    val expected = parameters.map { vector ->
                        DoubleArray(vector.size) { i ->
                            val old = vector[i]
                            vector[i] = old + 1e-6
                            val above = objective()
                            vector[i] = old - 1e-6
                            val below = objective()
                            vector[i] = old
                            old - step * (above - below) / 2e-6
                        }
                    }
                    fun normalize(vector: DoubleArray, unit: Boolean) {
                        val length = sqrt(dot(vector, vector))
                        val divisor = if (unit) length else maxOf(1.0, length)
                        for (i in vector.indices) vector[i] /= divisor
                    }
                    normals.forEach { normalize(expected[parameters.indexOf(it)], true) }
                    val batch = TransEDeviceBatch(
                        Nd4j.createFromArray(0, 0),
                        TransRDeviceSamples(
                            Nd4j.createFromArray(0, 1), Nd4j.createFromArray(1, 2),
                            Nd4j.createFromArray(0, 0), Nd4j.createFromArray(2, 2),
                        ),
                    )
                    try {
                        TransHBatchTrainer(entities, relations, normals, l1, margin, rate, precision, weight, epsilon).use { trainer ->
                            trainer.train(batch)
                            assertEquals(expectedLoss, trainer.loss(), 1e-4)
                            trainer.copyToHost()
                        }
                        for (i in parameters.indices) assertArrayEquals(expected[i], parameters[i], 2e-6)
                    } finally {
                        val samples = batch.samples
                        listOf(batch.relations, samples.heads, samples.tails, samples.negativeHeads, samples.negativeTails).forEach { it.close() }
                    }
                }
            }
        }
    }
    @Test
    fun zeroNormalUsesUnitBasisVector() {
        val entities = arrayOf(doubleArrayOf(0.1, 0.2), doubleArrayOf(0.3, -0.1))
        val relations = arrayOf(doubleArrayOf(0.1, 0.2))
        val normals = arrayOf(doubleArrayOf(0.0, 0.0))
        val batch = TransEDeviceBatch(
            Nd4j.createFromArray(0),
            TransRDeviceSamples(
                Nd4j.createFromArray(0), Nd4j.createFromArray(1),
                Nd4j.createFromArray(0), Nd4j.createFromArray(1),
            ),
        )
        try {
            TransHBatchTrainer(entities, relations, normals, false, 0.0, 0.01, DataType.DOUBLE).use { trainer ->
                trainer.train(batch)
                trainer.copyToHost()
            }
            assertArrayEquals(doubleArrayOf(1.0, 0.0), normals[0], 0.0)
        } finally {
            val samples = batch.samples
            listOf(batch.relations, samples.heads, samples.tails, samples.negativeHeads, samples.negativeTails).forEach { it.close() }
        }
    }

}
