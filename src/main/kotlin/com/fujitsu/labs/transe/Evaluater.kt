package com.fujitsu.labs.transe

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.runBlocking
import mu.KotlinLogging
import java.util.concurrent.atomic.AtomicInteger

class Evaluater {
    private val logger = KotlinLogging.logger {}

    private enum class Role { TAIL, HEAD, RELATION }

    fun evalTail0(
        triples: List<Triple<String, String, String>>,
        candidates: Set<String>,
        transE: Embedding,
    ): Double = evaluate(triples, transE, Role.TAIL, candidates)

    fun evalTail(
        triples: List<Triple<String, String, String>>,
        transE: Embedding,
    ): Double = evaluate(triples, transE, Role.TAIL)

    fun evalHead(
        triples: List<Triple<String, String, String>>,
        transE: Embedding,
    ): Double = evaluate(triples, transE, Role.HEAD)

    fun evalRelation(
        triples: List<Triple<String, String, String>>,
        transE: Embedding,
    ): Double = evaluate(triples, transE, Role.RELATION)

    private data class RankTotals(
        val rank: Long,
        val missing: Int,
    )

    private fun evaluate(
        triples: List<Triple<String, String, String>>,
        model: Embedding,
        role: Role,
        candidates: Set<String>? = null,
    ): Double {
        // Each key consists of the known arguments to the prediction; the value counts
        // all requested targets, including duplicate triples.
        val groups = LinkedHashMap<Pair<String, String>, MutableMap<String, Int>>()
        var skipped = 0
        for ((h, t, r) in triples) {
            if (h !in model.entity2id || t !in model.entity2id || r !in model.relation2id) {
                skipped++
                continue
            }
            val (key, target) =
                when (role) {
                    Role.TAIL -> (h to r) to t
                    Role.HEAD -> (t to r) to h
                    Role.RELATION -> (h to t) to r
                }
            val targets = groups.getOrPut(key) { LinkedHashMap() }
            targets[target] = (targets[target] ?: 0) + 1
        }
        val queries = groups.entries.toList()
        val threads = model.evaluationThreads
        val transR = model as? TransR
        // Keep projection tables bounded by the heap even when several workers process relations.
        // Large models and small restricted candidate sets use the normal scoring path instead.
        val tableBytes = model.entityVec.size.toLong() * (model.relationVec.firstOrNull()?.size ?: 0) * Double.SIZE_BYTES
        val reusable = transR != null && role != Role.RELATION && tableBytes <= Runtime.getRuntime().maxMemory() / (4L * threads)
        val work = if (reusable) queries.groupBy { it.key.second }.values.toList() else queries.map { listOf(it) }

        fun evaluateGroup(
            group: List<Map.Entry<Pair<String, String>, MutableMap<String, Int>>>,
            candidateThreads: Int,
        ): RankTotals {
            var total = 0L
            var missing = 0
            val projected =
                if (reusable && group.size > 1 &&
                    group.size.toLong() * (candidates?.size ?: model.entityVec.size) > model.entityVec.size
                ) {
                    transR!!.projectedEntitiesForEvaluation(group.first().key.second, candidateThreads)
                } else {
                    null
                }
            for ((key, targets) in group) {
                val (first, second) = key
                val scores =
                    if (projected != null) {
                        transR!!.scoresFromProjectedEntities(first, second, role == Role.HEAD, projected, candidates, candidateThreads)
                    } else {
                        when (role) {
                            Role.TAIL -> {
                                if (candidates == null) {
                                    model.tailScores(first, second, candidateThreads)
                                } else {
                                    model.restrictedTailScores(first, second, candidates, candidateThreads)
                                }
                            }

                            Role.HEAD -> {
                                model.headScores(second, first, candidateThreads)
                            }

                            Role.RELATION -> {
                                model.relationScores(first, second, candidateThreads)
                            }
                        }
                    }
                val ranks = scores.ranks(targets.keys)
                for ((name, count) in targets) {
                    val rank = ranks[name]
                    if (rank == null) missing += count else total += rank.toLong() * count
                }
            }
            return RankTotals(total, missing)
        }
        // Each work item is a distinct query or a group of queries sharing a TransR
        // projection. Workers have independent score buffers and accumulate local totals.
        val totals =
            if (threads > 1 && work.size >= threads) {
                runBlocking {
                    val next = AtomicInteger()
                    val parts =
                        List(threads) {
                            async(Dispatchers.Default) {
                                var total = 0L
                                var missing = 0
                                while (true) {
                                    val index = next.getAndIncrement()
                                    if (index >= work.size) break
                                    val part = evaluateGroup(work[index], 1)
                                    total += part.rank
                                    missing += part.missing
                                }
                                RankTotals(total, missing)
                            }
                        }.awaitAll()
                    RankTotals(parts.sumOf { it.rank }, parts.sumOf { it.missing })
                }
            } else {
                val parts = work.map { evaluateGroup(it, threads) }
                RankTotals(parts.sumOf { it.rank }, parts.sumOf { it.missing })
            }
        logger.info { "Self = ${totals.missing}" }
        logger.info { "Skip = $skipped" }
        return totals.rank.toDouble() / (triples.size - totals.missing - skipped)
    }
}
