package com.fujitsu.labs.transe.experiment

import com.fujitsu.labs.transe.Embedding

internal data class IndexedTriple(val head: Int, val relation: Int, val tail: Int)

internal data class RankMetrics(val queries: Long, val meanRank: Double, val hits10: Double)

internal data class EvaluationResult(val raw: RankMetrics, val filtered: RankMetrics)

internal class RankAccumulator {
    private var queries = 0L
    private var rankSum = 0.0
    private var hits = 0L

    fun add(rank: Double) {
        queries++
        rankSum += rank
        if (rank <= 10.0) hits++
    }

    fun metrics(): RankMetrics {
        require(queries > 0) { "No evaluation queries" }
        return RankMetrics(queries, rankSum / queries, 100.0 * hits / queries)
    }
}

internal class LinkPredictionEvaluation(knownTriples: Iterable<IndexedTriple>, private val predictRelations: Boolean = false) {
    private val heads = mutableMapOf<Pair<Int, Int>, MutableSet<Int>>()
    private val tails = mutableMapOf<Pair<Int, Int>, MutableSet<Int>>()
    private val relations = mutableMapOf<Pair<Int, Int>, MutableSet<Int>>()

    init {
        for ((h, r, t) in knownTriples) {
            if (predictRelations) {
                relations.getOrPut(h to t) { mutableSetOf() }.add(r)
            } else {
                heads.getOrPut(r to t) { mutableSetOf() }.add(h)
                tails.getOrPut(h to r) { mutableSetOf() }.add(t)
            }
        }
    }

    fun evaluate(
        model: Embedding,
        triples: List<IndexedTriple>,
    ): EvaluationResult {
        val raw = RankAccumulator()
        val filtered = RankAccumulator()
        val candidateCount = if (predictRelations) model.relation2id.size else model.entity2id.size
        for ((h, r, t) in triples) {
            if (predictRelations) {
                val ranks = ranks(r, candidateCount, relations[h to t].orEmpty()) { model.evaluationScore(h, it, t) }
                raw.add(ranks.first)
                filtered.add(ranks.second)
            } else {
                val headRanks = ranks(h, candidateCount, heads[r to t].orEmpty()) { model.evaluationScore(it, r, t) }
                val tailRanks = ranks(t, candidateCount, tails[h to r].orEmpty()) { model.evaluationScore(h, r, it) }
                raw.add(headRanks.first)
                raw.add(tailRanks.first)
                filtered.add(headRanks.second)
                filtered.add(tailRanks.second)
            }
        }
        return EvaluationResult(raw.metrics(), filtered.metrics())
    }

    companion object {
        // Use the average of the best and worst tied ranks. Always retain the target
        // when filtering known facts, including the target itself.
        internal inline fun ranks(
            target: Int,
            candidateCount: Int,
            known: Set<Int>,
            score: (Int) -> Double,
        ): Pair<Double, Double> {
            require(target in 0 until candidateCount)
            val targetScore = score(target)
            require(targetScore.isFinite()) { "Non-finite score for target $target" }
            var better = 0
            var tied = 0
            var filteredBetter = 0
            var filteredTied = 0
            for (candidate in 0 until candidateCount) {
                if (candidate == target) continue
                val value = score(candidate)
                require(value.isFinite()) { "Non-finite score for candidate $candidate" }
                if (value < targetScore) {
                    better++
                    if (candidate !in known) filteredBetter++
                } else if (value == targetScore) {
                    tied++
                    if (candidate !in known) filteredTied++
                }
            }
            return (1.0 + better + tied / 2.0) to (1.0 + filteredBetter + filteredTied / 2.0)
        }
    }
}
