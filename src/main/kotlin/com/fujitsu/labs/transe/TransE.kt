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
import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.ops.transforms.Transforms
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

    private val leftEntity: MutableMap<Int, MutableMap<Int, MutableList<Int>>> = mutableMapOf()
    private val rightEntity: MutableMap<Int, MutableMap<Int, MutableList<Int>>> = mutableMapOf()
    private val leftNum: MutableMap<Int, Double?> = mutableMapOf()
    private val rightNum: MutableMap<Int, Double?> = mutableMapOf()
    private var entityTable: GpuPredictionTable? = null
    private var relationTable: GpuPredictionTable? = null

    protected open val trainingEntityVec: Array<DoubleArray>
        get() = entityVec

    constructor(fileName: String) : super(fileName)
    constructor() : super()
    internal constructor(properties: Properties) : super(properties)

    override fun clearPredictionCaches() {
        super.clearPredictionCaches()
        entityTable = null
        relationTable = null
    }

    @Synchronized
    override fun getEntityNdMap(): Map<String, INDArray> {
        if (entityNdMap0.isEmpty() && entityVec.isNotEmpty()) {
            val table = GpuPredictionTable(entityVec, id2entity)
            entityTable = table
            entityNdMap0 = table.rows
        }
        return entityNdMap0
    }

    @Synchronized
    override fun getRelationNdMap(): Map<String, INDArray> {
        if (relationNdMap0.isEmpty() && relationVec.isNotEmpty()) {
            val table = GpuPredictionTable(relationVec, id2relation)
            relationTable = table
            relationNdMap0 = table.rows
        }
        return relationNdMap0
    }

    /**
     * ヘッドとテールからリレーションを予測するメソッド.
     */
    override fun predictRelation0(
        head: String,
        tail: String,
    ): Map<String, Double> {
        val entityMap = getEntityNdMap()
        val relationMap = getRelationNdMap()
        val vecA = entityMap[head]
        val vecR1 = entityMap[tail]!!
        val vecC = vecR1.sub(vecA)
        return scorePredictionRows(relationMap, relationTable, vecC, l1 = l1Flag)
    }

    /**
     * リレーションとテールからヘッドを予測するメソッド.
     */
    override fun predictHead0(
        relation: String,
        tail: String,
    ): Map<String, Double> {
        val entityMap = getEntityNdMap()
        val relationMap = getRelationNdMap()
        val vecA = relationMap[relation]
        val vecR1 = entityMap[tail]
        val vecC = vecR1!!.sub(vecA)
        return scorePredictionRows(entityMap, entityTable, vecC, l1 = l1Flag)
    }

    /**
     * 3つ組がナレッジグラフに含まれていそうかどうか予測する
     */
    override fun classify(
        head: String,
        relation: String,
        tail: String,
        score: Double,
    ): Boolean {
        val entityMap = getEntityNdMap()
        val relationMap = getRelationNdMap()
        val vecH = entityMap[head]
        val vecR = relationMap[relation]
        val vecT = entityMap[tail]
        val distance = distance(vecT!!, vecH!!.add(vecR))
        logger.debug("Distance: $distance")
        return (distance < score)
    }

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     */
    override fun predictTail0(
        head: String,
        relation: String,
    ): Map<String, Double> {
        val entityMap = getEntityNdMap()
        val relationMap = getRelationNdMap()
        val vecA = entityMap[head]
        val vecR1 = relationMap[relation]
        val vecC = vecA!!.add(vecR1)
        return scorePredictionRows(entityMap, entityTable, vecC, l1 = l1Flag)
    }

    override fun getNeighbours(node: String, score: Double): Map<String, Double> {
        val candidates = getEntityNdMap()
        return scorePredictionRows(candidates, entityTable, candidates.getValue(node)).filterValues { it > score }
    }

    override fun prepare(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): TransE {
        resetTrainingData()
        leftEntity.clear()
        rightEntity.clear()
        leftNum.clear()
        rightNum.clear()
        runBlocking {
            launch(Dispatchers.Default) {
                for (i in 0 until entities.size) {
                    entity2id[entities[i]] = i
                    id2entity[i] = entities[i]
                }
                entityNum = entities.size
            }
            launch(Dispatchers.Default) {
                for (i in 0 until relations.size) {
                    relation2id[relations[i]] = i
                    id2relation[i] = relations[i]
                }
                relationNum = relations.size
            }
        }

        for (triple in triples) {
            val head = entity2id.getValue(triple.first)
            val tail = entity2id.getValue(triple.second)
            val relation = relation2id.getValue(triple.third)
            leftEntity.getOrPut(relation) { mutableMapOf() }.getOrPut(head) { mutableListOf() }.add(tail)
            rightEntity.getOrPut(relation) { mutableMapOf() }.getOrPut(tail) { mutableListOf() }.add(head)
            add(head, tail, relation)
        }
        runBlocking {
            launch(Dispatchers.Default) {
                for (i in 0 until relationNum) {
                    var sum1 = 0.0
                    var sum2 = 0.0
                    for (value in leftEntity[i].orEmpty().values) {
                        sum1++
                        sum2 += value.size
                    }
                    leftNum.put(i, if (sum1 == 0.0) 0.0 else sum2 / sum1)
                }
            }
            launch(Dispatchers.Default) {
                for (i in 0 until relationNum) {
                    var sum1 = 0.0
                    var sum2 = 0.0
                    for (value in rightEntity[i].orEmpty().values) {
                        sum1++
                        sum2 += value.size
                    }
                    rightNum.put(i, if (sum1 == 0.0) 0.0 else sum2 / sum1)
                }
            }
        }
        logger.info("relationNum=$relationNum")
        logger.info("entityNum=$entityNum")
        return this
    }

    private fun distance(
        first: INDArray,
        second: INDArray,
    ): Double = if (l1Flag) Transforms.manhattanDistance(first, second) else Transforms.euclideanDistance(first, second)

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
        clearPredictionCaches()
        logger.info("Start Initializing")
        val timeElapsed = measureTimeMillis { initializeVectors() }
        logger.info("End Initializing (${timeElapsed}ms)")
        if (transEBatchSize > 0 && trainingEntityVec.isNotEmpty() && relationVec.isNotEmpty()) {
            trainGpu(validation, patience, epochs)
        } else train(validation, patience, epochs)
        clearPredictionCaches()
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
        fun initialize(count: Int): Array<DoubleArray> {
            if (transEBatchSize == 0 || count == 0) return Array(count) { randomVector() }
            val bound = 6.0 / sqrt(n.toDouble())
            val vectors = Array(count) { DoubleArray(0) }
            for (start in 0 until count step 8192) {
                val size = minOf(8192, count - start)
                org.nd4j.linalg.factory.Nd4j.rand(transEPrecision, size.toLong(), n.toLong()).use { block ->
                    val values = block.muli(2 * bound).subi(bound).toDoubleMatrix()
                    for (i in values.indices) vectors[start + i] = values[i]
                }
            }
            return vectors
        }
        relationVec = initialize(relationNum).also { it.forEach(::normalizeUnit) }
        entityVec = initialize(entityNum)
        linkTrainingVectors()
    }

    protected open fun linkTrainingVectors() {}

    internal fun samplesPerEpoch(): Int = fbH.size

    private fun trainGpu(validation: List<Triple<Int, Int, Int>>, patience: Int?, epochs: Int) {
        val vectors = trainingEntityVec
        val parameters = (vectors.asSequence() + relationVec.asSequence()).distinct().toList()
        vectors.forEach(::normalizeUnit)
        var bestRank = Double.POSITIVE_INFINITY
        var bestVectors: List<DoubleArray>? = null
        var staleEpochs = 0
        TransEBatchTrainer(vectors, relationVec, l1Flag, margin, rate, transEPrecision).use { trainer ->
            if (fbH.isNotEmpty() && epochs > 0) {
                val probabilities = DoubleArray(relationNum) { r ->
                    val right = rightNum.getValue(r)!!
                    val total = right + leftNum.getValue(r)!!
                    if (method == 0 || total == 0.0) 0.5 else right / total
                }
                val sizes = (0 until minOf(nbatches, fbH.size)).flatMap { batch ->
                    val count = samplesInBatch(batch)
                    (0 until count step transEBatchSize).map { minOf(transEBatchSize, count - it) }
                }
                TransRNegativeSampler(vectors.size, fbH, fbL, fbR, leftEntity, rightEntity, probabilities).use { sampler ->
                    for (epoch in 0 until epochs) {
                        trainer.resetLoss()
                        sampler.forEachShuffledBatch(sizes, onEmptyBatch = trainer::normalizeEntities, action = trainer::train)
                        res = trainer.loss()
                        logger.info("epoch:$epoch $res")
                        if (validation.isNotEmpty()) {
                            trainer.copyToHost()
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
                }
            }
            trainer.copyToHost()
        }
        bestVectors?.forEachIndexed { index, vector -> vector.copyInto(parameters[index]) }
    }

    private fun train(
        validation: List<Triple<Int, Int, Int>>,
        patience: Int?,
        epochs: Int,
    ) {
        logger.info("Start Learning")
        val vectors = trainingEntityVec
        val order = (0 until samplesPerEpoch()).toMutableList()
        // TransU's embedding rows also include predicate-only identifiers used as entity candidates.
        vectors.forEach { normalizeUnit(it) }
        val parameters = (vectors.asSequence() + relationVec.asSequence()).distinct().toList()
        var bestRank = Double.POSITIVE_INFINITY
        var bestVectors: List<DoubleArray>? = null
        var staleEpochs = 0
        for (epoch in 0 until epochs) {
            res = 0.0
            order.shuffle()
            var start = 0
            for (batch in 0 until minOf(nbatches, order.size)) {
                val end = start + samplesInBatch(batch)
                val pairs = ArrayList<TrainingPair>(end - start)
                for (position in start until end) {
                    val i = order[position]
                    val head = fbH[i]
                    val tail = fbL[i]
                    val relation = fbR[i]
                    val probability = if (method == 0) 0.5 else rightNum[relation]!! / (rightNum[relation]!! + leftNum[relation]!!)
                    val (replacement, replaceTail) =
                        sampleNegative(head, tail, relation, rand(0.0, 1.0) < probability, vectors.size)
                            ?: continue
                    pairs.add(
                        TrainingPair(head, tail, relation, if (replaceTail) head else replacement, if (replaceTail) replacement else tail),
                    )
                }
                updateBatch(pairs)
                // Restore the entity constraint before the next minibatch and for final inference.
                vectors.forEach { normalizeUnit(it) }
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

    internal data class TrainingPair(val head: Int, val tail: Int, val relation: Int, val negativeHead: Int, val negativeTail: Int)

    // Array keys use reference identity, so shared entity/predicate rows are updated once per batch.
    internal fun updateBatch(pairs: List<TrainingPair>) {
        val gradients = mutableMapOf<DoubleArray, DoubleArray>()
        val vectors = trainingEntityVec
        for ((headId, tailId, relationId, negativeHeadId, negativeTailId) in pairs) {
            val head = vectors[headId]
            val tail = vectors[tailId]
            val relation = relationVec[relationId]
            val negativeHead = vectors[negativeHeadId]
            val negativeTail = vectors[negativeTailId]
            val positive = score(head, relation, tail)
            val negative = score(negativeHead, relation, negativeTail)
            val loss = margin + positive - negative
            if (loss <= 0.0) continue
            res += loss
            val headGradient = gradients.getOrPut(head) { DoubleArray(n) }
            val tailGradient = gradients.getOrPut(tail) { DoubleArray(n) }
            val relationGradient = gradients.getOrPut(relation) { DoubleArray(n) }
            val negativeHeadGradient = gradients.getOrPut(negativeHead) { DoubleArray(n) }
            val negativeTailGradient = gradients.getOrPut(negativeTail) { DoubleArray(n) }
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
        // Algorithm 1 sums the gradients before taking a single SGD step.
        for ((vector, gradient) in gradients) {
            for (i in vector.indices) vector[i] -= rate * gradient[i]
        }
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
