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

    @Test
    fun translationBatchesMixRelationsAndSkipFullyBlockedPositives() {
        val eligible = listOf(Triple(0, 1, 0), Triple(1, 2, 0), Triple(2, 0, 1))
        val saturated = (0 until 3).flatMap { head -> (0 until 3).map { tail -> Triple(head, tail, 2) } }
        val triples = eligible + saturated
        sampler(3, triples, doubleArrayOf(0.5, 0.5, 0.5)).use { sampler ->
            val observed = mutableSetOf<Int>()
            var count = 0
            sampler.forEachTranslationBatch(512, 17) { batch ->
                val relations = batch.relations.toIntVector()
                val heads = batch.samples.heads.toIntVector()
                val tails = batch.samples.tails.toIntVector()
                val negativeHeads = batch.samples.negativeHeads.toIntVector()
                val negativeTails = batch.samples.negativeTails.toIntVector()
                assertTrue(relations.size in 1..17)
                count += relations.size
                for (i in relations.indices) {
                    observed.add(relations[i])
                    assertTrue(Triple(heads[i], tails[i], relations[i]) in eligible)
                    assertFalse(Triple(negativeHeads[i], negativeTails[i], relations[i]) in triples)
                }
            }
            assertTrue(count in 1..511)
            assertEquals(setOf(0, 1), observed)
        }
        sampler(3, eligible, doubleArrayOf(0.5, 0.5)).use { sampler ->
            var count = 0L
            sampler.forEachTranslationBatch(129, 16) { count += it.relations.length() }
            assertEquals(129L, count)
        }
    }
    @Test
    fun shuffledEpochVisitsEachUsablePositiveExactlyOnce() {
        val triples = listOf(Triple(0, 0, 0), Triple(0, 1, 0), Triple(1, 0, 0))
        for (entityCount in listOf(2, 3)) {
            sampler(entityCount, triples, doubleArrayOf(0.5)).use { sampler ->
                val seen = mutableListOf<Triple<Int, Int, Int>>()
                var denominator = 0L
                sampler.forEachShuffledBatch(listOf(2, 1)) { batch ->
                    denominator += batch.sampleCount
                    val heads = batch.samples.heads.toIntVector()
                    val tails = batch.samples.tails.toIntVector()
                    val relations = batch.relations.toIntVector()
                    val negativeHeads = batch.samples.negativeHeads.toIntVector()
                    val negativeTails = batch.samples.negativeTails.toIntVector()
                    for (i in heads.indices) {
                        seen.add(Triple(heads[i], tails[i], relations[i]))
                        assertFalse(Triple(negativeHeads[i], negativeTails[i], relations[i]) in triples)
                    }
                }
                val expected = triples.filterIndexed { index, _ -> sampler.canSample(index) }
                assertEquals(expected.toSet(), seen.toSet())
                assertEquals(expected.size, seen.size)
                if (entityCount == 3) assertEquals(3L, denominator)
                else {
                    // A batch containing only the blocked positive can be skipped.
                    assertTrue(denominator in 2L..3L)
                }
            }
        }
    }

    @Test
    fun labeledSamplingRetainsFullyBlockedPositivesWithoutFalseNegatives() {
        val dense = (0 until 2).flatMap { h -> (0 until 2).map { t -> Triple(h, t, 0) } }
        val triples = dense + Triple(0, 1, 1)
        sampler(2, triples, doubleArrayOf(0.5, 0.5)).use { sampler ->
            var count = 0
            val observed = mutableSetOf<Int>()
            sampler.forEachLabeledBatch(256, 17) { batch ->
                val relation = batch.relations.toIntVector()
                val heads = batch.samples.heads.toIntVector()
                val tails = batch.samples.tails.toIntVector()
                val negativeHeads = batch.samples.negativeHeads.toIntVector()
                val negativeTails = batch.samples.negativeTails.toIntVector()
                val valid = checkNotNull(batch.negativeMask).castTo(org.nd4j.linalg.api.buffer.DataType.INT).toIntVector()
                count += relation.size
                for (i in relation.indices) {
                    observed.add(relation[i])
                    assertTrue(Triple(heads[i], tails[i], relation[i]) in triples)
                    assertEquals(if (relation[i] == 0) 0 else 1, valid[i])
                    if (valid[i] == 0) {
                        assertEquals(heads[i], negativeHeads[i])
                        assertEquals(tails[i], negativeTails[i])
                    } else {
                        assertFalse(Triple(negativeHeads[i], negativeTails[i], relation[i]) in triples)
                    }
                }
            }
            assertEquals(256, count)
            assertEquals(setOf(0, 1), observed)
        }
    }

}
