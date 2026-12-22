package com.fujitsu.labs.transe

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.nd4j.linalg.api.buffer.DataType
import org.nd4j.linalg.factory.Nd4j

class TransRBatchTrainerTest {
    @Test
    fun sharedRowsReceiveOneAccumulatedUpdateForRepeatedSamples() {
        for (precision in listOf(DataType.DOUBLE, DataType.FLOAT)) {
            for (l1 in listOf(true, false)) {
                assertSharedUpdate(l1, precision)
            }
        }
    }

    private fun assertSharedUpdate(l1: Boolean, precision: DataType) {
        val tolerance = if (precision == DataType.DOUBLE) 1e-9 else 1e-6
        val shared = doubleArrayOf(0.2, 0.0)
        val entities = arrayOf(shared, doubleArrayOf(0.0, 0.1), doubleArrayOf(-0.1, 0.0))
        val relations = arrayOf(shared)
        val matrices = arrayOf(arrayOf(doubleArrayOf(1.0, 0.0), doubleArrayOf(0.0, 1.0)))
        val sample = TransRTrainingSample(0, 1, 0, 0, 2)
        TransRBatchTrainer(entities, relations, matrices, l1, 1.0, 0.1, precision).use { trainer ->
            trainer.train(listOf(sample, sample))
            assertEquals(if (l1) 2.0 else 1.84, trainer.loss(), tolerance)
            trainer.copyToHost()
        }
        assertArrayEquals(if (l1) doubleArrayOf(0.2, 0.4) else doubleArrayOf(0.28, 0.08), shared, tolerance)
        assertArrayEquals(if (l1) doubleArrayOf(0.2, -0.1) else doubleArrayOf(0.16, 0.06), entities[1], tolerance)
        assertArrayEquals(doubleArrayOf(-0.3, 0.0), entities[2], tolerance)
        assertArrayEquals(if (l1) doubleArrayOf(1.02, 0.04) else doubleArrayOf(1.028, 0.008), matrices[0][0], tolerance)
        assertArrayEquals(if (l1) doubleArrayOf(0.02, 0.98) else doubleArrayOf(0.016, 0.996), matrices[0][1], tolerance)
    }

    @Test
    fun selfLoopEndpointsCancelInDeviceIncidenceMatrix() {
        for (precision in listOf(DataType.DOUBLE, DataType.FLOAT)) {
            val tolerance = if (precision == DataType.DOUBLE) 1e-9 else 1e-6
            val entities = arrayOf(doubleArrayOf(0.2, 0.0), doubleArrayOf(0.1, -0.1))
            val relations = arrayOf(doubleArrayOf(0.1, 0.2))
            val matrices = arrayOf(arrayOf(doubleArrayOf(1.0, 0.0), doubleArrayOf(0.0, 1.0)))
            TransRBatchTrainer(entities, relations, matrices, false, 0.5, 0.1, precision).use { trainer ->
                trainer.train(listOf(TransRTrainingSample(0, 0, 0, 0, 1)))
                assertEquals(0.42, trainer.loss(), tolerance)
                trainer.copyToHost()
            }
            assertArrayEquals(doubleArrayOf(0.24, 0.06), entities[0], tolerance)
            assertArrayEquals(doubleArrayOf(0.06, -0.16), entities[1], tolerance)
            assertArrayEquals(doubleArrayOf(0.12, 0.22), relations[0], tolerance)
            assertArrayEquals(doubleArrayOf(1.004, 0.006), matrices[0][0], tolerance)
            assertArrayEquals(doubleArrayOf(0.004, 1.006), matrices[0][1], tolerance)
        }
    }

    @Test
    fun inactiveSamplesDoNotContributeToSharedParameterGradients() {
        for (precision in listOf(DataType.DOUBLE, DataType.FLOAT)) {
            val tolerance = if (precision == DataType.DOUBLE) 1e-9 else 1e-6
            val shared = doubleArrayOf(0.2, 0.0)
            val entities = arrayOf(shared, doubleArrayOf(0.0, 0.1), doubleArrayOf(-0.1, 0.0))
            val relations = arrayOf(shared)
            val matrices = arrayOf(arrayOf(doubleArrayOf(1.0, 0.0), doubleArrayOf(0.0, 1.0)))
            val inactive = TransRTrainingSample(0, 1, 0, 0, 2)
            val active = TransRTrainingSample(0, 2, 0, 0, 1)
            TransRBatchTrainer(entities, relations, matrices, false, 0.05, 0.1, precision).use { trainer ->
                trainer.train(listOf(inactive, active))
                assertEquals(0.13, trainer.loss(), tolerance)
                trainer.copyToHost()
            }
            assertArrayEquals(doubleArrayOf(0.16, -0.04), shared, tolerance)
            assertArrayEquals(doubleArrayOf(-0.08, 0.12), entities[1], tolerance)
            assertArrayEquals(doubleArrayOf(0.0, 0.0), entities[2], tolerance)
            assertArrayEquals(doubleArrayOf(0.986, -0.004), matrices[0][0], tolerance)
            assertArrayEquals(doubleArrayOf(-0.008, 1.002), matrices[0][1], tolerance)
        }
    }

    @Test
    fun compactingMultipleBatchesPreservesSequentialUpdatesAndSharedRows() {
        for (precision in listOf(DataType.DOUBLE, DataType.FLOAT)) {
            val tolerance = if (precision == DataType.DOUBLE) 1e-9 else 1e-6
            val entities = arrayOf(doubleArrayOf(0.2, 0.0), doubleArrayOf(0.1, -0.1), doubleArrayOf(-0.2, 0.2))
            val expectedEntities = entities.map { it.copyOf() }.toTypedArray()
            val relations = arrayOf(entities[0], doubleArrayOf(0.3, 0.1))
            val expectedRelations = arrayOf(expectedEntities[0], relations[1].copyOf())
            val matrices = arrayOf(
                arrayOf(doubleArrayOf(1.0, 0.1), doubleArrayOf(-0.2, 0.8)),
                arrayOf(doubleArrayOf(0.9, -0.1), doubleArrayOf(0.3, 1.0)),
            )
            val expectedMatrices = matrices.map { matrix -> matrix.map { it.copyOf() }.toTypedArray() }.toTypedArray()
            val batches = listOf(
                listOf(TransRTrainingSample(0, 1, 0, 0, 2), TransRTrainingSample(1, 0, 0, 2, 0)),
                listOf(TransRTrainingSample(2, 0, 1, 1, 0)),
                listOf(TransRTrainingSample(2, 1, 0, 2, 0)),
            )
            val expectedLoss = TransRBatchTrainer(expectedEntities, expectedRelations, expectedMatrices, false, 1.0, 0.1, precision).use { trainer ->
                batches.forEach(trainer::train)
                trainer.copyToHost()
                trainer.loss()
            }
            val deviceBatches = batches.map { batch ->
                TransRDeviceBatch(batch.first().relation, TransRDeviceSamples(
                    Nd4j.createFromArray(*batch.map { it.head }.toIntArray()),
                    Nd4j.createFromArray(*batch.map { it.tail }.toIntArray()),
                    Nd4j.createFromArray(*batch.map { it.negativeHead }.toIntArray()),
                    Nd4j.createFromArray(*batch.map { it.negativeTail }.toIntArray()),
                ))
            }
            try {
                TransRBatchTrainer(entities, relations, matrices, false, 1.0, 0.1, precision).use { trainer ->
                    trainer.trainWindow(deviceBatches)
                    trainer.copyToHost()
                    assertEquals(expectedLoss, trainer.loss(), tolerance)
                }
            } finally {
                for ((_, samples) in deviceBatches) {
                    listOf(samples.heads, samples.tails, samples.negativeHeads, samples.negativeTails).forEach { it.close() }
                }
            }
            for (i in entities.indices) assertArrayEquals(expectedEntities[i], entities[i], tolerance)
            for (i in relations.indices) {
                assertArrayEquals(expectedRelations[i], relations[i], tolerance)
                for (row in matrices[i].indices) assertArrayEquals(expectedMatrices[i][row], matrices[i][row], tolerance)
            }
        }
    }

    @Test
    fun combinedNormalizationEnforcesBothEntityConstraints() {
        val entities = arrayOf(doubleArrayOf(2.0, 0.0), doubleArrayOf(0.0, 2.0))
        val relations = arrayOf(doubleArrayOf(2.0, 0.0))
        val matrices = arrayOf(arrayOf(doubleArrayOf(2.0, 0.0), doubleArrayOf(0.0, 2.0)))
        TransRBatchTrainer(entities, relations, matrices, false, 1.0, 0.0).use { trainer ->
            trainer.train(listOf(TransRTrainingSample(0, 1, 0, 1, 1)))
            trainer.copyToHost()
        }
        assertArrayEquals(doubleArrayOf(0.5, 0.0), entities[0], 1e-9)
        assertArrayEquals(doubleArrayOf(0.0, 0.5), entities[1], 1e-9)
        assertArrayEquals(doubleArrayOf(1.0, 0.0), relations[0], 1e-9)
    }

    @Test
    fun gpuInitializationRetainsSharedRowsAndTruncatedDistributions() {
        for (precision in listOf(DataType.DOUBLE, DataType.FLOAT)) {
            // A one-dimensional relation has the narrowest bounds (one sigma).
            val entities = Array(64) { DoubleArray(1) }
            val predicateOnly = Array(64) { DoubleArray(1) }
            val relations = arrayOf(entities[0], *predicateOnly)
            val matrices = Array(relations.size) { emptyArray<DoubleArray>() }
            TransRBatchTrainer(entities + predicateOnly, relations, matrices, true, 1.0, 0.1, precision, entities.size).use { trainer ->
                trainer.copyToHost()
            }
            assertTrue(entities.all { it[0].isFinite() && kotlin.math.abs(it[0]) <= 1.000001 })
            assertTrue(predicateOnly.all { it[0].isFinite() && kotlin.math.abs(it[0]) <= 1.0 })
            assertTrue(entities.any { it[0] != 0.0 })
            assertTrue(predicateOnly.any { it[0] != 0.0 })
            assertEquals(entities[0][0], relations[0][0], 0.0)
            for (matrix in matrices) assertEquals(1.0, matrix[0][0], 0.0)
        }
    }
    @Test
    fun mixedRelationsUseSingleSnapshotForSharedParametersAndProjectionGradients() {
        val entities = arrayOf(doubleArrayOf(0.2, 0.1), doubleArrayOf(-0.3, 0.2), doubleArrayOf(0.1, -0.2))
        val relations = arrayOf(entities[0], doubleArrayOf(0.1, 0.3))
        val matrices = arrayOf(
            arrayOf(doubleArrayOf(1.0, 0.1), doubleArrayOf(-0.1, 0.8)),
            arrayOf(doubleArrayOf(0.8, -0.1), doubleArrayOf(0.2, 1.0)),
        )
        val samples = listOf(TransRTrainingSample(0, 1, 0, 0, 2), TransRTrainingSample(1, 2, 1, 0, 2))
        val parameters = (entities.asList() + relations.asList() + matrices.flatMap { it.asList() }).distinct()
        val margin = 2.0
        val rate = 0.01
        fun score(h: Int, t: Int, r: Int): Double = relations[r].indices.sumOf { column ->
            val residual = relations[r][column] + entities[h].indices.sumOf { row ->
                (entities[h][row] - entities[t][row]) * matrices[r][row][column]
            }
            residual * residual
        }
        fun loss() = samples.sumOf { p ->
            maxOf(0.0, margin + score(p.head, p.tail, p.relation) - score(p.negativeHead, p.negativeTail, p.relation))
        }
        val expectedLoss = loss()
        val expected = parameters.map { vector ->
            DoubleArray(vector.size) { i ->
                val old = vector[i]
                vector[i] = old + 1e-6
                val above = loss()
                vector[i] = old - 1e-6
                val below = loss()
                vector[i] = old
                old - rate * (above - below) / 2e-6
            }
        }
        TransRBatchTrainer(entities, relations, matrices, false, margin, rate).use { trainer ->
            trainer.train(samples)
            assertEquals(expectedLoss, trainer.loss(), 1e-9)
            trainer.copyToHost()
        }
        val learned = (entities.asList() + relations.asList() + matrices.flatMap { it.asList() }).distinct()
        for (i in learned.indices) assertArrayEquals(expected[i], learned[i], 1e-8)
    }

}
