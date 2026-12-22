package com.fujitsu.labs.transe

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.nd4j.linalg.api.buffer.DataType
import org.nd4j.linalg.factory.Nd4j

class TransEBatchTrainerTest {
    @Test
    fun repeatedSharedRowsAccumulateAllContributions() {
        for (precision in listOf(DataType.DOUBLE, DataType.FLOAT)) {
            val delta = if (precision == DataType.DOUBLE) 1e-9 else 1e-6
            val shared = doubleArrayOf(0.2, 0.1)
            val entities = arrayOf(shared, doubleArrayOf(0.1, 0.2))
            val relations = arrayOf(shared)
            val batch = TransEDeviceBatch(
                Nd4j.createFromArray(0, 0),
                TransRDeviceSamples(
                    Nd4j.createFromArray(0, 0),
                    Nd4j.createFromArray(1, 1),
                    Nd4j.createFromArray(0, 0),
                    Nd4j.createFromArray(0, 0),
                ),
            )
            try {
                TransEBatchTrainer(entities, relations, false, 1.0, 0.1, precision).use { trainer ->
                    trainer.train(batch)
                    assertEquals(2 * (1.0 + 0.3 - kotlin.math.sqrt(0.05)), trainer.loss(), delta)
                    trainer.copyToHost()
                }
                val qx = 0.2 / kotlin.math.sqrt(0.05)
                val qy = 0.1 / kotlin.math.sqrt(0.05)
                val updatedShared = doubleArrayOf(0.2 - 0.2 * (2 - qx), 0.1 + 0.2 * qy)
                val updatedTail = doubleArrayOf(0.3, 0.2)
                for (vector in listOf(updatedShared, updatedTail)) {
                    val norm = kotlin.math.sqrt(vector.sumOf { it * it })
                    for (i in vector.indices) vector[i] /= norm
                }
                assertArrayEquals(updatedShared, shared, delta)
                assertArrayEquals(updatedTail, entities[1], delta)
            } finally {
                val s = batch.samples
                listOf(batch.relations, s.heads, s.tails, s.negativeHeads, s.negativeTails).forEach { it.close() }
            }
        }
    }

    @Test
    fun mixedRelationsUseSnapshotGradientsAndIgnoreInactivePairs() {
        val entities = arrayOf(doubleArrayOf(0.0), doubleArrayOf(0.2), doubleArrayOf(0.5))
        val relations = arrayOf(doubleArrayOf(0.5), doubleArrayOf(0.1))
        val batch = TransEDeviceBatch(
            Nd4j.createFromArray(0, 1),
            TransRDeviceSamples(
                Nd4j.createFromArray(0, 0),
                Nd4j.createFromArray(1, 1),
                Nd4j.createFromArray(0, 0),
                Nd4j.createFromArray(2, 2),
            ),
        )
        try {
            TransEBatchTrainer(entities, relations, true, 0.05, 0.1, DataType.DOUBLE).use { trainer ->
                trainer.train(batch)
                // Relation 0: positive residual 0.3, negative 0.0.
                // Relation 1: positive distance 0.1, negative 0.4, inactive.
                assertEquals(0.35, trainer.loss(), 1e-9)
                trainer.copyToHost()
            }
            assertArrayEquals(doubleArrayOf(-1.0), entities[0], 1e-9)
            assertArrayEquals(doubleArrayOf(1.0), entities[1], 1e-9)
            assertArrayEquals(doubleArrayOf(1.0), entities[2], 1e-9)
            assertArrayEquals(doubleArrayOf(0.4), relations[0], 1e-9)
            assertArrayEquals(doubleArrayOf(0.1), relations[1], 1e-9)
        } finally {
            val s = batch.samples
            listOf(batch.relations, s.heads, s.tails, s.negativeHeads, s.negativeTails).forEach { it.close() }
        }
    }

    @Test
    fun gpuInitializationNormalizesEntitiesAndTranslations() {
        for (precision in listOf(DataType.DOUBLE, DataType.FLOAT)) {
            val entities = Array(64) { DoubleArray(3) }
            val predicateOnly = Array(32) { DoubleArray(3) }
            val relations = arrayOf(entities[0], *predicateOnly)
            TransEBatchTrainer(entities + predicateOnly, relations, true, 1.0, 0.1, precision, entities.size).use { trainer ->
                trainer.copyToHost()
            }
            for (vector in entities + predicateOnly) {
                assertTrue(vector.all { it.isFinite() })
                assertTrue(vector.sumOf { it * it } <= 1.000001)
            }
            assertTrue(entities.any { row -> row.any { it != 0.0 } })
            assertTrue(predicateOnly.any { row -> row.any { it != 0.0 } })
            assertArrayEquals(entities[0], relations[0], 0.0)
        }
    }
}
