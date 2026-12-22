package com.fujitsu.labs.transe

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.sqrt

class FastTransETrainerTest {
    @Test
    fun negativeSamplingSkipsAllKnownEntitiesIncludingDuplicatesAndBoundaries() {
        val triples =
            listOf(
                FastTransETrainer.TrainingTriple(0, 0, 0),
                FastTransETrainer.TrainingTriple(0, 0, 2),
                FastTransETrainer.TrainingTriple(0, 0, 2),
                FastTransETrainer.TrainingTriple(0, 0, 4),
                FastTransETrainer.TrainingTriple(2, 0, 0),
                FastTransETrainer.TrainingTriple(4, 0, 0),
                FastTransETrainer.TrainingTriple(0, 1, 1),
            )
        val tails = FastTransETrainer.NegativeIndex(triples, byHead = true, relationCount = 2)
        val heads = FastTransETrainer.NegativeIndex(triples, byHead = false, relationCount = 2)
        for (sample in triples.indices) {
            val triple = triples[sample]
            val expectedTails =
                (0 until 5).filter { candidate ->
                    triples.none { it.head == triple.head && it.relation == triple.relation && it.tail == candidate }
                }
            val expectedHeads =
                (0 until 5).filter { candidate ->
                    triples.none { it.tail == triple.tail && it.relation == triple.relation && it.head == candidate }
                }
            assertEquals(expectedTails, (0 until tails.available(sample, 5)).map { tails.entityAt(sample, it) })
            assertEquals(expectedHeads, (0 until heads.available(sample, 5)).map { heads.entityAt(sample, it) })
        }
    }

    @Test
    fun updateMatchesSequentialPositiveAndNegativeFastTransXSteps() {
        val trainer = FastTransETrainer(3, 1, listOf(FastTransETrainer.TrainingTriple(0, 0, 1)), 1, 0.1, 1.0, false)
        FastTransETrainer::class.java.getDeclaredField("entities").apply { isAccessible = true }.set(trainer, floatArrayOf(0.2f, 0.4f, 0.1f))
        FastTransETrainer::class.java.getDeclaredField("translations").apply { isAccessible = true }.set(trainer, floatArrayOf(0.1f))

        assertEquals(0.9, trainer.update(0, 0, 1, 2, true), 1e-6)
        assertArrayEquals(doubleArrayOf(0.4, 0.3, 0.0), trainer.entityVectors().map { it[0] }.toDoubleArray(), 1e-6)
        assertEquals(0.3, trainer.relationVectors()[0][0], 1e-6)
    }

    @Test(timeout = 5000)
    fun denseEmptyAndSmallGraphsTrainWithMoreThreadsAndBatchesThanTriples() {
        val dense = FastTransETrainer(1, 1, listOf(FastTransETrainer.TrainingTriple(0, 0, 0)), 2, 0.01, 1.0, true)
        val losses = mutableListOf<Double>()
        dense.run(3, 100, 8) { _, loss -> losses.add(loss) }
        assertEquals(listOf(0.0, 0.0, 0.0), losses)
        val empty = FastTransETrainer(3, 1, emptyList(), 2, 0.01, 1.0, true)
        empty.run(3, 100, 8) { _, _ -> error("No training samples") }
        assertEquals(3, empty.entityVectors().size)
        assertTrue(empty.entityVectors().all { row -> row.all(Double::isFinite) })
        val small = FastTransETrainer(3, 1, listOf(FastTransETrainer.TrainingTriple(0, 0, 1)), 2, 0.01, 1.0, true)
        small.run(3, 100, 8) { _, loss -> assertTrue(loss.isFinite()) }
        assertTrue(small.entityVectors().all { row -> sqrt(row.sumOf { it * it }) <= 1.000001 })
    }
}
