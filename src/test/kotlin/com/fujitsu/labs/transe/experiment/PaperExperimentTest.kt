package com.fujitsu.labs.transe.experiment

import com.fujitsu.labs.transe.ComplEx
import com.fujitsu.labs.transe.Embedding
import com.fujitsu.labs.transe.SparseAdam
import com.fujitsu.labs.transe.TransE
import com.fujitsu.labs.transe.TransH
import com.fujitsu.labs.transe.TransR
import com.fujitsu.labs.transe.TransU
import com.fujitsu.labs.transe.TransUComplEx
import com.fujitsu.labs.transe.TransUTransH
import com.fujitsu.labs.transe.TransUTransR
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class PaperExperimentTest {
    @get:Rule
    val folder = TemporaryFolder()

    @Test
    fun rawAndFilteredRanksIncludeTiesAndKeepTarget() {
        val scores = doubleArrayOf(0.2, 0.3, 0.3, 0.1, 0.4)
        val ranks = LinkPredictionEvaluation.ranks(1, scores.size, setOf(0, 1, 2)) { scores[it] }
        assertEquals(3.5, ranks.first, 0.0)
        assertEquals(2.0, ranks.second, 0.0)
        val accumulator = RankAccumulator()
        accumulator.add(1.0)
        accumulator.add(10.0)
        accumulator.add(11.0)
        assertEquals(22.0 / 3.0, accumulator.metrics().meanRank, 1e-12)
        assertEquals(200.0 / 3.0, accumulator.metrics().hits10, 1e-12)
    }

    @Test
    fun evaluatorFiltersKnownAlternativesInBothPredictionTasks() {
        val model =
            object : TransE() {
                override fun evaluationScore(
                    head: Int,
                    relation: Int,
                    tail: Int,
                ): Double = (head + tail - relation).toDouble()
            }
        model.prepare(listOf("a", "b", "c"), listOf("r", "s"), listOf(Triple("a", "b", "r")))
        val target = IndexedTriple(0, 0, 1)
        val known = listOf(target, IndexedTriple(0, 0, 0), IndexedTriple(0, 1, 1))
        val entity = LinkPredictionEvaluation(known).evaluate(model, listOf(target))
        assertEquals(2L, entity.raw.queries)
        assertEquals(1.5, entity.raw.meanRank, 0.0)
        assertEquals(1.0, entity.filtered.meanRank, 0.0)
        val relation = LinkPredictionEvaluation(known, true).evaluate(model, listOf(target))
        assertEquals(1L, relation.raw.queries)
        assertEquals(2.0, relation.raw.meanRank, 0.0)
        assertEquals(1.0, relation.filtered.meanRank, 0.0)
    }

    @Test
    fun fb15kSplitsAndCandidateRoles() {
        val directory = folder.newFolder()
        directory.resolve("train.txt").writeText("a\tr\tb\n")
        directory.resolve("valid.txt").writeText("a\ts\tc\n")
        directory.resolve("test.txt").writeText("b\tr\tc\n")
        val data = PaperDataset.fb15k(directory)
        assertEquals(listOf(Triple("a", "b", "r")), data.train)
        assertEquals(listOf(Triple("b", "c", "r")), data.test)
        assertEquals(3, data.known.size)
        assertEquals(listOf("a", "b", "c"), data.entities)
        assertEquals(listOf("r", "s"), data.relations)
        assertFalse("r" in data.entities)
    }

    @Test
    fun speckledUsesEveryTripleAndIncludesPropertiesAsEntityCandidates() {
        val file = folder.newFile("graph.ttl")
        file.writeText("@prefix ex: <http://example.org/> .\nex:a ex:r ex:b .\nex:r ex:type ex:P .\n")
        val data = PaperDataset.speckled(file)
        assertEquals(data.train, data.test)
        assertEquals(2, data.train.size)
        assertEquals(1, data.propertyEndpointTriples)
        assertTrue("http://example.org/type" in data.entities)
        assertFalse("http://example.org/a" in data.relations)
    }

    @Test
    fun speckledHoldoutIsReproducibleAndDisjoint() {
        val file = folder.newFile("split.ttl")
        file.writeText("@prefix ex: <http://example.org/> .\n" + (1..10).joinToString("\n") { "ex:a ex:r ex:b$it ." })
        val full = PaperDataset.speckled(file)
        val first = PaperDataset.speckled(file, 0.8, 0)
        val repeat = PaperDataset.speckled(file, 0.8, 0)
        assertEquals(8, first.train.size)
        assertEquals(2, first.test.size)
        assertTrue(first.train.toSet().intersect(first.test.toSet()).isEmpty())
        assertEquals(full.known.toSet(), first.known.toSet())
        assertEquals(full.entities, first.entities)
        assertEquals(full.relations, first.relations)
        assertEquals(first.train, repeat.train)
        assertEquals(first.test, repeat.test)
        assertFalse(first.train == PaperDataset.speckled(file, 0.8, 1).train)
    }

    @Test
    fun adamUpdatesAreSeededForAllModels() {
        val factories: List<(String) -> Embedding> =
            listOf(::TransE, ::TransH, ::TransR, ::TransU, ::TransUTransH, ::TransUTransR, ::ComplEx, ::TransUComplEx)
        val params = folder.newFile("model.properties")
        val entities = listOf("a", "b", "c", "r")
        val relations = listOf("r")
        val triples = listOf(Triple("a", "b", "r"), Triple("r", "c", "r"))
        for (factory in factories) {
            fun train(epochs: Int): Embedding {
                params.writeText(
                    "n=4\nrate=0.001\nmethod=0\nmargin=10\nl1Flag=false\nnbatches=2\nnepoch=$epochs\nseed=42\noptimizer=adam\n",
                )
                return factory(params.path).prepare(entities, relations, triples).also { it.run() }
            }
            val initial = train(0)
            val first = train(2)
            val second = train(2)
            assertTrue(first.entityVec.indices.any { !first.entityVec[it].contentEquals(initial.entityVec[it]) })
            for (i in first.entityVec.indices) assertArrayEquals(first.entityVec[i], second.entityVec[i], 0.0)
            for (h in entities.indices) {
                for (t in entities.indices) {
                    assertEquals(first.evaluationScore(h, 0, t), second.evaluationScore(h, 0, t), 0.0)
                }
            }
        }
    }

    @Test
    fun transEAdamUsesAccumulatedBatchGradient() {
        val params = folder.newFile("transe-adam.properties")
        params.writeText("n=2\nrate=0.01\nmethod=0\nmargin=10\nl1Flag=false\nnbatches=1\nnepoch=1\nseed=42\noptimizer=adam\n")
        val model = TransE(params.path)
        model.entityVec = arrayOf(doubleArrayOf(0.0, 0.0), doubleArrayOf(1.0, 0.0), doubleArrayOf(0.0, 1.0))
        val relation = doubleArrayOf(0.0, 0.0)
        Embedding::class.java.getDeclaredField("relationVec").apply { isAccessible = true }.set(model, arrayOf(relation))
        model.updateBatch(listOf(TransE.TrainingPair(0, 1, 0, 0, 2), TransE.TrainingPair(0, 2, 0, 1, 2)))
        val diagonal = 1.0 / kotlin.math.sqrt(2.0)
        assertArrayEquals(
            doubleArrayOf(0.01 * (1 + diagonal) / (1 + diagonal + 1e-8), -0.01 * diagonal / (diagonal + 1e-8)),
            relation,
            1e-12,
        )
    }

    @Test
    fun adamUsesBiasCorrectionAndIndependentRowState() {
        val adam = SparseAdam(0.01)
        val first = doubleArrayOf(1.0)
        val second = doubleArrayOf(1.0)
        adam.update(first, doubleArrayOf(2.0))
        assertEquals(1.0 - 0.01 * 2 / (2 + 1e-8), first[0], 1e-12)
        adam.update(first, doubleArrayOf(-1.0))
        val mean = (0.9 * 0.2 - 0.1) / (1 - 0.9 * 0.9)
        val variance = (0.999 * 0.004 + 0.001) / (1 - 0.999 * 0.999)
        assertEquals(1.0 - 0.01 * 2 / (2 + 1e-8) - 0.01 * mean / (kotlin.math.sqrt(variance) + 1e-8), first[0], 1e-12)
        adam.update(second, doubleArrayOf(2.0))
        assertEquals(1.0 - 0.01 * 2 / (2 + 1e-8), second[0], 1e-12)
    }
}
