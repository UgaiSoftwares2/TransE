package com.fujitsu.labs.transe

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class TransRNegativeSamplerTest {
    private fun sampler(entityCount: Int, triples: List<Triple<Int, Int, Int>>, probabilities: DoubleArray): TransRNegativeSampler {
        val left = triples.groupBy { it.third }.mapValues { (_, group) ->
            group.groupBy { it.first }.mapValues { (_, neighbours) -> neighbours.map { it.second } }
        }
        val right = triples.groupBy { it.third }.mapValues { (_, group) ->
            group.groupBy { it.second }.mapValues { (_, neighbours) -> neighbours.map { it.first } }
        }
        return TransRNegativeSampler(entityCount, triples.map { it.first }, triples.map { it.second }, triples.map { it.third }, left, right, probabilities)
    }

    @Test
    fun samplesOnlyValidComplementIdsEvenWithDuplicatePositives() {
        val triples = listOf(0, 2, 4, 4, 5).map { Triple(0, it, 0) }
        sampler(7, triples, doubleArrayOf(1.0)).use { sampler ->
            sampler.withSamples(IntArray(1000)) { samples ->
                assertTrue(samples.negativeHeads.toIntVector().all { it == 0 })
                assertEquals(setOf(1, 3, 6), samples.negativeTails.toIntVector().toSet())
            }
        }
    }

    @Test
    fun fallsBackToOtherEndpointWhenPreferredSideHasNoValidCandidate() {
        val triples = (0 until 4).map { Triple(0, it, 0) } + (0 until 3).map { Triple(1, it, 0) }
        sampler(4, triples, doubleArrayOf(1.0)).use { sampler ->
            sampler.withSamples(intArrayOf(0, 4)) { samples ->
                val heads = samples.negativeHeads.toIntVector()
                val tails = samples.negativeTails.toIntVector()
                assertTrue(heads[0] in 2..3)
                assertEquals(0, tails[0])
                assertEquals(1, heads[1])
                assertEquals(3, tails[1])
            }
        }
        sampler(4, triples.map { Triple(it.second, it.first, it.third) }, doubleArrayOf(0.0)).use { sampler ->
            sampler.withSamples(intArrayOf(0, 4)) { samples ->
                val heads = samples.negativeHeads.toIntVector()
                val tails = samples.negativeTails.toIntVector()
                assertEquals(0, heads[0])
                assertTrue(tails[0] in 2..3)
                assertEquals(3, heads[1])
                assertEquals(1, tails[1])
            }
        }
    }

    @Test
    fun samplesPredicateOnlyTransUIdentifierFromExtendedEntityUniverse() {
        val triples = (0 until 3).map { Triple(0, it, 0) }
        sampler(4, triples, doubleArrayOf(1.0)).use { sampler ->
            sampler.withSamples(intArrayOf(0, 1, 2)) { samples ->
                assertTrue(samples.negativeTails.toIntVector().all { it == 3 })
            }
        }
    }

    @Test
    fun fullyConnectedRelationDoesNotProduceFalseNegatives() {
        val triples = (0 until 2).flatMap { head -> (0 until 2).map { tail -> Triple(head, tail, 0) } }
        sampler(2, triples, doubleArrayOf(0.5)).use { sampler ->
            for (index in triples.indices) assertFalse(sampler.canSample(index))
        }
    }

    @Test
    fun gpuPositiveSamplingGroupsBatchesByRelationAndSkipsUnusableTriples() {
        val eligible = listOf(Triple(0, 1, 0), Triple(1, 2, 0), Triple(2, 0, 1))
        val saturated = (0 until 3).flatMap { head -> (0 until 3).map { tail -> Triple(head, tail, 2) } }
        val triples = eligible + saturated
        sampler(3, triples, doubleArrayOf(0.5, 0.5, 0.5, 0.5)).use { sampler ->
            val observed = mutableSetOf<Int>()
            var samples = 0
            sampler.forEachBatch(512, 17) { relation, batch ->
                observed.add(relation)
                val heads = batch.heads.toIntVector()
                val tails = batch.tails.toIntVector()
                val negativeHeads = batch.negativeHeads.toIntVector()
                val negativeTails = batch.negativeTails.toIntVector()
                assertTrue(heads.size in 1..17)
                samples += heads.size
                for (i in heads.indices) {
                    assertTrue(Triple(heads[i], tails[i], relation) in eligible)
                    assertFalse(Triple(negativeHeads[i], negativeTails[i], relation) in triples)
                }
            }
            assertTrue(samples in 1..511)
            assertEquals(setOf(0, 1), observed)
        }
        sampler(3, eligible, doubleArrayOf(0.5, 0.5)).use { sampler ->
            var samples = 0L
            sampler.forEachBatch(129, 16) { _, batch -> samples += batch.heads.length() }
            assertEquals(129L, samples)
        }
    }
}
