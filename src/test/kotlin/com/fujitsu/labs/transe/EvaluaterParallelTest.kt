package com.fujitsu.labs.transe

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.file.Files
import java.util.concurrent.atomic.AtomicInteger

class EvaluaterParallelTest {
    @Test
    fun groupedParallelEvaluationMatchesPerTripleRankingForEveryModel() {
        val params = Files.createTempFile("parallel-evaluation", ".properties")
        try {
            Files.writeString(params, "n=5\nrate=0.001\nmargin=1\nmethod=0\nl1Flag=true\nnbatches=3\nnepoch=3\nthreads=8\n")
            val entities = List(32) { "e$it" }
            val relations = List(4) { "r$it" }
            val training = List(128) { Triple(entities[it % 32], entities[(it * 3 + 1) % 32], relations[it % 4]) }
            val evaluation =
                training + entities.map { Triple("e0", it, "r0") } +
                    listOf(
                        Triple("e0", "e1", "r0"),
                        Triple("e0", "e1", "r0"),
                        Triple("e0", "e0", "r0"),
                        Triple("unknown", "e1", "r0"),
                        Triple("e0", "unknown", "r0"),
                        Triple("e0", "e1", "unknown"),
                    )
            val candidates = entities.filterIndexed { i, _ -> i % 2 == 0 }.toSet()
            val evaluator = Evaluater()
            val factories: List<(String) -> Embedding> = listOf(::TransE, ::TransD, ::TransH, ::TransR)
            for (factory in factories) {
                val model = factory(params.toString())
                model.prepare(entities, relations, training).run()

                fun expected(
                    predict: (Triple<String, String, String>) -> Map<String, Double>,
                    target: (Triple<String, String, String>) -> String,
                ): Double {
                    val ranks =
                        evaluation.mapNotNull { triple ->
                            if (triple.first !in model.entity2id || triple.second !in model.entity2id ||
                                triple.third !in model.relation2id
                            ) {
                                null
                            } else {
                                predict(triple)
                                    .keys
                                    .indexOf(target(triple))
                                    .takeIf { it >= 0 }
                                    ?.plus(1)
                            }
                        }
                    return ranks.average()
                }
                assertEquals(
                    expected({ model.predictTail0(it.first, it.third) }, { it.second }),
                    evaluator.evalTail(evaluation, model),
                    0.0,
                )
                assertEquals(
                    expected({ model.predictHead0(it.third, it.second) }, { it.first }),
                    evaluator.evalHead(evaluation, model),
                    0.0,
                )
                assertEquals(
                    expected({ model.predictRelation0(it.first, it.second) }, { it.third }),
                    evaluator.evalRelation(evaluation, model),
                    0.0,
                )
                assertEquals(
                    expected({ model.predictTail00(it.first, it.third, candidates) }, { it.second }),
                    evaluator.evalTail0(evaluation, candidates, model),
                    0.0,
                )
                assertTrue(evaluator.evalTail(emptyList(), model).isNaN())
                assertTrue(evaluator.evalTail0(evaluation, emptySet(), model).isNaN())
                // Evaluation-scoped projection reuse must never outlive the evaluated parameters.
                model.entityVec[0][0] += 0.5
                assertEquals(
                    expected({ model.predictTail0(it.first, it.third) }, { it.second }),
                    evaluator.evalTail(evaluation, model),
                    0.0,
                )
            }
        } finally {
            Files.deleteIfExists(params)
        }
    }

    @Test
    fun repeatedQueriesAreEvaluatedOnceAndTiedRanksKeepCandidateOrder() {
        val calls = AtomicInteger()
        val model =
            object : TransE() {
                override fun tailScores(
                    head: String,
                    relation: String,
                    parallelism: Int,
                ): CandidateScores {
                    calls.incrementAndGet()
                    return super.tailScores(head, relation, parallelism)
                }
            }
        val entities = List(32) { "e$it" }
        model.prepare(entities, listOf("r"), emptyList())
        model.entityVec = Array(entities.size) { doubleArrayOf(0.0) }
        model.relationVec = arrayOf(doubleArrayOf(0.0))
        val evaluation = entities.map { Triple("e0", it, "r") } + List(100) { Triple("e0", "e0", "r") }
        val result = Evaluater().evalTail(evaluation, model)
        assertEquals((32 * 33 / 2 + 100).toDouble() / 132, result, 0.0)
        assertEquals(1, calls.get())
    }
}
