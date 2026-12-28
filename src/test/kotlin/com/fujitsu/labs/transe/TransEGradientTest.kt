package com.fujitsu.labs.transe

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test
import kotlin.math.sqrt

class TransEGradientTest {
    private fun model(
        l1: Boolean,
        dimension: Int = 2,
        rate: Double = 0.001,
    ): TransE {
        val params =
            kotlin.io.path
                .createTempFile()
                .toFile()
        params.deleteOnExit()
        params.writeText("n=$dimension\nrate=$rate\nmethod=0\nmargin=10.0\nl1Flag=$l1\nnbatches=1\nnepoch=1\n")
        return TransE(params.path)
    }

    private fun setRelation(
        model: TransE,
        relation: DoubleArray,
    ) {
        Embedding::class.java
            .getDeclaredField("relationVec")
            .apply { isAccessible = true }
            .set(model, arrayOf(relation))
    }

    @Test
    fun batchGradientsUseSameParametersAndEuclideanDistance() {
        val model = model(false)
        model.entityVec = arrayOf(doubleArrayOf(0.0, 0.0), doubleArrayOf(1.0, 0.0), doubleArrayOf(0.0, 1.0))
        val relation = doubleArrayOf(0.0, 0.0)
        setRelation(model, relation)
        val pairs = listOf(TransE.TrainingPair(0, 1, 0, 0, 2), TransE.TrainingPair(0, 2, 0, 1, 2))
        model.updateBatch(pairs)
        val diagonal = 1.0 / sqrt(2.0)
        assertArrayEquals(doubleArrayOf(0.001 * (1.0 + diagonal), -0.001 * diagonal), relation, 1e-12)
        assertArrayEquals(doubleArrayOf(0.001, 0.0), model.entityVec[0], 1e-12)
    }

    @Test
    fun selfLoopAndZeroResidualCancelSharedUpdates() {
        val model = model(true, 1, 0.1)
        val entities = arrayOf(doubleArrayOf(0.0), doubleArrayOf(1.0))
        val relation = doubleArrayOf(1.0)
        model.entityVec = entities
        setRelation(model, relation)
        model.updateBatch(listOf(TransE.TrainingPair(0, 0, 0, 0, 1)))
        assertEquals(0.0, entities[0][0], 1e-12)
        assertEquals(1.0, entities[1][0], 1e-12)
        assertEquals(0.9, relation[0], 1e-12)
    }

    @Test
    fun euclideanZeroResidualUsesZeroSubgradient() {
        val model = model(false)
        val head = doubleArrayOf(0.0, 0.0)
        val tail = doubleArrayOf(1.0, 0.0)
        val negative = doubleArrayOf(1.0, 1.0)
        val relation = doubleArrayOf(1.0, 0.0)
        model.entityVec = arrayOf(head, tail, negative)
        setRelation(model, relation)
        model.updateBatch(listOf(TransE.TrainingPair(0, 1, 0, 0, 2)))
        assertArrayEquals(doubleArrayOf(1.0, -0.001), relation, 1e-12)
        assertArrayEquals(doubleArrayOf(1.0, 0.0), tail, 1e-12)
    }

    @Test
    fun sharedEntityAndRelationAccumulateIntoSameRow() {
        val model = model(true, 1, 0.1)
        val entities = arrayOf(doubleArrayOf(0.5), doubleArrayOf(0.2), doubleArrayOf(2.0))
        model.entityVec = entities
        setRelation(model, entities[0])
        model.updateBatch(listOf(TransE.TrainingPair(0, 1, 0, 0, 2)))
        assertEquals(0.1, entities[0][0], 1e-12)
        assertEquals(0.3, entities[1][0], 1e-12)
        assertEquals(2.1, entities[2][0], 1e-12)
    }
}
