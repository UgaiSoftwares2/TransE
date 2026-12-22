package com.fujitsu.labs.transe

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test
import org.nd4j.linalg.api.buffer.DataType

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
        assertArrayEquals(if (l1) doubleArrayOf(0.2, 0.2) else doubleArrayOf(0.24, 0.04), shared, tolerance)
        assertArrayEquals(if (l1) doubleArrayOf(0.1, 0.0) else doubleArrayOf(0.08, 0.08), entities[1], tolerance)
        assertArrayEquals(doubleArrayOf(-0.2, 0.0), entities[2], tolerance)
        assertArrayEquals(if (l1) doubleArrayOf(1.01, 0.02) else doubleArrayOf(1.014, 0.004), matrices[0][0], tolerance)
        assertArrayEquals(if (l1) doubleArrayOf(0.01, 0.99) else doubleArrayOf(0.008, 0.998), matrices[0][1], tolerance)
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
            assertArrayEquals(doubleArrayOf(0.18, -0.02), shared, tolerance)
            assertArrayEquals(doubleArrayOf(-0.04, 0.11), entities[1], tolerance)
            assertArrayEquals(doubleArrayOf(-0.05, 0.0), entities[2], tolerance)
            assertArrayEquals(doubleArrayOf(0.993, -0.002), matrices[0][0], tolerance)
            assertArrayEquals(doubleArrayOf(-0.004, 1.001), matrices[0][1], tolerance)
        }
    }
}
