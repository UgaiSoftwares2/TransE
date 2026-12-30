/*
 * To change this license header, choose License Headers in Project Properties.
 * To change this template file, choose Tools | Templates
 * and open the template in the editor.
 */
package com.fujitsu.labs.transe

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import mu.KotlinLogging
import java.util.Properties
import kotlin.math.abs
import kotlin.math.sign
import kotlin.math.sqrt
import kotlin.system.measureTimeMillis

/**
 * TransEを用いた学習、予測を行うクラス.
 * @author ugai@fujitsu.com
 */
open class TransE : Embedding {
    private val logger = KotlinLogging.logger {}

    protected open val trainingEntityVec: Array<DoubleArray>
        get() = entityVec

    constructor(fileName: String) : super(fileName)
    constructor() : super()
    internal constructor(properties: Properties) : super(properties)

    override fun predictTail0(
        head: String,
        relation: String,
    ) = tailScores(head, relation).ranked()

    internal override fun tailScores(
        head: String,
        relation: String,
        parallelism: Int,
    ): CandidateScores {
        val query = arrayAdd(entityVec[entity2id.getValue(head)], relationVec[relation2id.getValue(relation)])
        return candidateScores(true, query.size, parallelism = parallelism) { vectorDistance(query, entityVec[it]) }
    }

    internal override fun restrictedTailScores(
        head: String,
        relation: String,
        candidates: Set<String>,
        parallelism: Int,
    ): CandidateScores {
        val query = arrayAdd(entityVec[entity2id.getValue(head)], relationVec[relation2id.getValue(relation)])
        val names = candidates.toList()
        return scoreCandidates(
            IntArray(names.size) {
                entity2id.getValue(names[it])
            },
            names,
            parallelism,
            query.size,
        ) { vectorDistance(query, entityVec[it]) }
    }

    override fun predictHead0(
        relation: String,
        tail: String,
    ) = headScores(relation, tail).ranked()

    internal override fun headScores(
        relation: String,
        tail: String,
        parallelism: Int,
    ): CandidateScores {
        val query = arraySub(entityVec[entity2id.getValue(tail)], relationVec[relation2id.getValue(relation)])
        return candidateScores(true, query.size, parallelism = parallelism) { vectorDistance(query, entityVec[it]) }
    }

    override fun predictRelation0(
        head: String,
        tail: String,
    ) = relationScores(head, tail).ranked()

    internal override fun relationScores(
        head: String,
        tail: String,
        parallelism: Int,
    ): CandidateScores {
        val query = arraySub(entityVec[entity2id.getValue(tail)], entityVec[entity2id.getValue(head)])
        return candidateScores(false, query.size, parallelism = parallelism) { vectorDistance(query, relationVec[it]) }
    }

    override fun classify(
        head: String,
        relation: String,
        tail: String,
        score: Double,
    ): Boolean =
        this.score(entityVec[entity2id.getValue(head)], relationVec[relation2id.getValue(relation)], entityVec[entity2id.getValue(tail)]) <
            score

    fun constructKG(score: Double): List<Triple<String, String, String>> {
        val workers = minOf(threads, entityVec.size)
        if (workers == 0) return emptyList()
        val results = Array(workers) { mutableListOf<Triple<String, String, String>>() }
        runBlocking {
            repeat(workers) { worker ->
                launch(Dispatchers.Default) {
                    val start = worker * entityVec.size / workers
                    val end = (worker + 1) * entityVec.size / workers
                    val local = results[worker]
                    for (h in start until end) {
                        for (r in relationVec.indices) {
                            val query = arrayAdd(entityVec[h], relationVec[r])
                            for (t in entityVec.indices) {
                                if (vectorDistance(entityVec[t], query) < score) {
                                    local.add(Triple(id2entity.getValue(h), id2relation.getValue(r), id2entity.getValue(t)))
                                }
                            }
                        }
                    }
                }
            }
        }
        return results.flatMap { it }
    }

    override fun prepare(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): TransE {
        prepareGraph(entities, relations, triples)
        return this
    }

    override fun saveVectors(fileName: String) = saveAlignedVectors(fileName)

    override fun loadVectors(fileName: String) = loadAlignedVectors(fileName)

    override fun run() = run(emptyList())

    /** Train up to nepoch epochs, retaining the best raw mean rank on supplied validation triples. */
    fun run(
        validationTriples: List<Triple<String, String, String>>,
        patience: Int? = null,
    ) = runTraining(validationTriples, patience, nepoch)

    internal fun pretrain(epochs: Int) = runTraining(emptyList(), null, epochs)

    internal fun copyRelationVectors(): Array<DoubleArray> = Array(relationVec.size) { relationVec[it].copyOf() }

    private fun runTraining(
        validationTriples: List<Triple<String, String, String>>,
        patience: Int?,
        epochs: Int,
    ) {
        require(n > 0) { "Embedding dimension must be positive" }
        require(rate.isFinite() && rate > 0) { "Learning rate must be finite and positive" }
        require(margin.isFinite() && margin >= 0) { "Margin must be finite and non-negative" }
        require(nbatches > 0 && epochs >= 0) { "Invalid batch or epoch count" }
        require(patience == null || (patience > 0 && validationTriples.isNotEmpty())) { "Patience requires validation triples" }
        val validation =
            validationTriples.map { (head, tail, relation) ->
                Triple(
                    requireNotNull(entity2id[head]) { "Unknown validation entity: $head" },
                    requireNotNull(entity2id[tail]) { "Unknown validation entity: $tail" },
                    requireNotNull(relation2id[relation]) { "Unknown validation relation: $relation" },
                )
            }
        adam?.reset()
        logger.info("Start Initializing")
        val timeElapsed = measureTimeMillis { initializeVectors() }
        logger.info("End Initializing (${timeElapsed}ms)")
        train(validation, patience, epochs)
    }

    protected fun randomVector(): DoubleArray {
        val bound = 6.0 / sqrt(n.toDouble())
        return DoubleArray(n) { rand(-bound, bound) }
    }

    private fun normalizeUnit(vector: DoubleArray) {
        val length = vecLen(vector)
        if (length == 0.0) {
            vector[0] = 1.0
        } else {
            for (i in vector.indices) vector[i] /= length
        }
    }

    protected open fun initializeVectors() {
        relationVec = initializeRows(relationNum) { randomVector().also { normalizeUnit(it) } }
        entityVec = initializeRows(entityNum) { randomVector() }
    }

    internal fun samplesPerEpoch(): Int = fbH.size

    private fun train(
        validation: List<Triple<Int, Int, Int>>,
        patience: Int?,
        epochs: Int,
    ) {
        logger.info("Start Learning")
        val vectors = trainingEntityVec
        val order = (0 until samplesPerEpoch()).toMutableList()
        val uniqueVectors = vectors.distinct()
        val entityRows = uniqueVectors.toSet()
        // TransU's embedding rows also include predicate-only identifiers used as entity candidates.
        parallelRows(uniqueVectors.size, threads) { normalizeUnit(uniqueVectors[it]) }
        val parameters = (vectors.asSequence() + relationVec.asSequence()).distinct().toList()
        val sampler = batchSampler()
        val random = java.util.SplittableRandom()
        var bestRank = Double.POSITIVE_INFINITY
        var bestVectors: List<DoubleArray>? = null
        var staleEpochs = 0
        for (epoch in 0 until epochs) {
            res = 0.0
            order.shuffle()
            var start = 0
            for (batch in 0 until minOf(nbatches, order.size)) {
                val end = start + samplesInBatch(batch)
                val pairs = sampler.sampleBatch(order, start, end, threads, random, ::TrainingPair)
                val changed = updateBatch(pairs).filter { it in entityRows }
                // Every entity was normalized initially. Unchanged rows already satisfy the constraint.
                parallelRows(changed.size, threads) { normalizeUnit(changed[it]) }
                start = end
            }
            logger.info("epoch:$epoch $res")
            if (validation.isNotEmpty()) {
                val rank = validationMeanRank(validation)
                logger.info("validation mean rank:$rank")
                if (rank < bestRank) {
                    bestRank = rank
                    bestVectors = parameters.map { it.copyOf() }
                    staleEpochs = 0
                } else {
                    staleEpochs++
                    if (patience != null && staleEpochs >= patience) break
                }
            }
        }
        // Restore values in place so TransU's shared references remain intact.
        bestVectors?.forEachIndexed { index, vector -> vector.copyInto(parameters[index]) }
    }

    internal data class TrainingPair(
        val head: Int,
        val tail: Int,
        val relation: Int,
        val negativeHead: Int,
        val negativeTail: Int,
    )

    // Array keys use reference identity, so shared entity/predicate rows are updated once per batch.
    internal fun updateBatch(pairs: List<TrainingPair>): Set<DoubleArray> {
        val vectors = trainingEntityVec
        val gradients =
            parallelGradients(pairs, threads) { (headId, tailId, relationId, negativeHeadId, negativeTailId), local ->
                val head = vectors[headId]
                val tail = vectors[tailId]
                val relation = relationVec[relationId]
                val negativeHead = vectors[negativeHeadId]
                val negativeTail = vectors[negativeTailId]
                val positive = score(head, relation, tail)
                val negative = score(negativeHead, relation, negativeTail)
                val loss = margin + positive - negative
                if (loss <= 0.0) return@parallelGradients
                local.loss += loss
                val headGradient = local.gradient(head)
                val tailGradient = local.gradient(tail)
                val relationGradient = local.gradient(relation)
                val negativeHeadGradient = local.gradient(negativeHead)
                val negativeTailGradient = local.gradient(negativeTail)
                for (i in 0 until n) {
                    val p = distanceGradient(head[i] + relation[i] - tail[i], positive)
                    val q = distanceGradient(negativeHead[i] + relation[i] - negativeTail[i], negative)
                    headGradient[i] += p
                    relationGradient[i] += p - q
                    tailGradient[i] -= p
                    negativeHeadGradient[i] -= q
                    negativeTailGradient[i] += q
                }
            }
        updateGradients(gradients)
        return gradients.rows.keys
    }

    private fun distanceGradient(
        residual: Double,
        distance: Double,
    ): Double =
        if (l1Flag) {
            sign(residual)
        } else if (distance == 0.0) {
            0.0
        } else {
            residual / distance
        }

    private fun score(
        head: DoubleArray,
        relation: DoubleArray,
        tail: DoubleArray,
    ): Double {
        var sum = 0.0
        for (i in head.indices) {
            val residual = head[i] + relation[i] - tail[i]
            sum += if (l1Flag) abs(residual) else residual * residual
        }
        return if (l1Flag) sum else sqrt(sum)
    }

    private fun validationMeanRank(triples: List<Triple<Int, Int, Int>>): Double {
        var total = 0.0
        for ((h, t, r) in triples) {
            val head = entityVec[h]
            val tail = entityVec[t]
            val relation = relationVec[r]
            val target = score(head, relation, tail)
            var headRank = 1.0
            var tailRank = 1.0
            for (i in entityVec.indices) {
                if (i != h) headRank += rankContribution(score(entityVec[i], relation, tail), target)
                if (i != t) tailRank += rankContribution(score(head, relation, entityVec[i]), target)
            }
            total += headRank + tailRank
        }
        return total / (2.0 * triples.size)
    }

    private fun rankContribution(
        candidate: Double,
        target: Double,
    ): Double =
        when {
            candidate < target -> 1.0
            candidate == target -> 0.5
            else -> 0.0
        }
}
