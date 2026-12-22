package com.fujitsu.labs.transe

import mu.KotlinLogging

class Evaluater {
    private val logger = KotlinLogging.logger {}

    fun evalTail0(triples: List<Triple<String, String, String>>, candidates: Set<String>, transE: Embedding): Double =
        evaluate(triples, transE) { (h, t, r) -> transE.restrictedTailScores(h, r, candidates).rank(t) }

    fun evalTail(triples: List<Triple<String, String, String>>, transE: Embedding): Double =
        evaluate(triples, transE) { (h, t, r) -> transE.tailScores(h, r).rank(t) }

    fun evalHead(triples: List<Triple<String, String, String>>, transE: Embedding): Double =
        evaluate(triples, transE) { (h, t, r) -> transE.headScores(r, t).rank(h) }

    fun evalRelation(triples: List<Triple<String, String, String>>, transE: Embedding): Double =
        evaluate(triples, transE) { (h, t, r) -> transE.relationScores(h, t).rank(r) }

    private fun evaluate(triples: List<Triple<String, String, String>>, model: Embedding, rank: (Triple<String, String, String>) -> Int?): Double {
        var total = 0.0
        var missing = 0
        var skipped = 0
        for (triple in triples) {
            if (triple.first !in model.entity2id || triple.second !in model.entity2id || triple.third !in model.relation2id) {
                skipped++
                continue
            }
            val result = rank(triple)
            if (result == null) missing++ else total += result
        }
        logger.info { "Self = $missing" }
        logger.info { "Skip = $skipped" }
        return total / (triples.size - missing - skipped)
    }
}
