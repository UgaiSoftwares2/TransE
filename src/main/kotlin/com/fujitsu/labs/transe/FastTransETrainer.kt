package com.fujitsu.labs.transe

import kotlin.math.abs

/**
 * Fast-TransX-style L1 margin training with asynchronous shared rows.
 * https://github.com/thunlp/Fast-TransX/blob/master/transE/transE.cpp
 */
internal class FastTransETrainer(
    entityCount: Int,
    relationCount: Int,
    triples: List<TrainingTriple>,
    dimension: Int,
    rate: Double,
    margin: Double,
    bernoulli: Boolean,
) : FastTransXTrainer(entityCount, relationCount, triples, dimension, dimension, rate, margin, bernoulli) {
    override fun update(
        head: Int,
        relation: Int,
        tail: Int,
        replacement: Int,
        replaceTail: Boolean,
        scratch: FloatArray,
    ): Double {
        val h = head * dimension
        val t = tail * dimension
        val r = relation * dimension
        val alternate = replacement * dimension
        val nh = if (replaceTail) h else alternate
        val nt = if (replaceTail) alternate else t

        var positive = 0.0f
        var negative = 0.0f
        for (i in 0 until dimension) {
            positive += abs(entities[t + i] - entities[h + i] - translations[r + i])
            negative += abs(entities[nt + i] - entities[nh + i] - translations[r + i])
        }
        val hinge = margin + positive - negative
        if (hinge > 0.0f) {
            for (i in 0 until dimension) {
                // Fast-TransX evaluates the negative sign after the positive update
                // to the same coordinate, including rows shared by both triples.
                val positiveStep = if (entities[t + i] - entities[h + i] - translations[r + i] > 0.0f) step else -step
                translations[r + i] += positiveStep
                entities[h + i] += positiveStep
                entities[t + i] -= positiveStep
                val negativeStep = if (entities[nt + i] - entities[nh + i] - translations[r + i] > 0.0f) step else -step
                translations[r + i] -= negativeStep
                entities[nh + i] -= negativeStep
                entities[nt + i] += negativeStep
            }
        }
        normalize(translations, r, dimension)
        normalize(entities, h, dimension)
        if (t != h) normalize(entities, t, dimension)
        if (alternate != h && alternate != t) normalize(entities, alternate, dimension)
        return hinge.coerceAtLeast(0.0f).toDouble()
    }

}
