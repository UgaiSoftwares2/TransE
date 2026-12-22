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
        return scorePredictionRows(relationMap, relationTable, vecC)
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
        return scorePredictionRows(entityMap, entityTable, vecC)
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
        val distance = Transforms.euclideanDistance(vecT!!, vecH!!.add(vecR))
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
        return scorePredictionRows(entityMap, entityTable, vecC)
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

    override fun run() {
        clearPredictionCaches()
        res = 0.0
        if (transEBatchSize == 0) {
            logger.info("Start Initializing")
            val timeElapsed = measureTimeMillis { initializeVectors() }
            logger.info("End Initializing (${timeElapsed}ms)")
            train()
        } else {
            entityVec = Array(entityNum) { DoubleArray(n) }
            relationVec = Array(relationNum) { DoubleArray(n) }
            linkTrainingVectors()
            trainGpu(entityNum)
        }
    }

    protected fun randomVector(): DoubleArray =
        DoubleArray(n) {
            randn(0.0, 1.0 / n, -6.0 / Math.sqrt(n.toDouble()), 6.0 / Math.sqrt(n.toDouble()))
        }.also { norm(it) }

    protected open fun initializeVectors() {
        entityVec = Array(entityNum) { randomVector() }
        relationVec = Array(relationNum) { randomVector() }
        linkTrainingVectors()
    }

    protected open fun linkTrainingVectors() {}

    internal fun samplesPerEpoch(): Int = fbH.size

    private fun tailProbability(relation: Int): Double {
        val right = rightNum.getValue(relation)!!
        val total = right + leftNum.getValue(relation)!!
        return if (method == 0 || total == 0.0) 0.5 else right / total
    }

    private fun trainGpu(initialEntityCount: Int? = null) {
        val vectors = trainingEntityVec
        if (vectors.isEmpty() && relationVec.isEmpty()) return
        TransEBatchTrainer(vectors, relationVec, l1Flag, margin, rate, transEPrecision, initialEntityCount).use { trainer ->
            if (samplesPerEpoch() > 0 && nepoch > 0) {
                val probabilities = DoubleArray(relationNum, ::tailProbability)
                TransRNegativeSampler(vectors.size, fbH, fbL, fbR, leftEntity, rightEntity, probabilities).use { sampler ->
                    repeat(nepoch) { epoch ->
                        trainer.resetLoss()
                        sampler.forEachTranslationBatch(samplesPerEpoch(), transEBatchSize, trainer::train)
                        res = trainer.loss()
                        logger.info("epoch:$epoch $res")
                    }
                }
            }
            trainer.copyToHost()
        }
    }

    private fun train() {
        logger.info("Start Learning")
        val vectors = trainingEntityVec
        val samplesPerEpoch = samplesPerEpoch()
        for (epoch in 0 until nepoch) {
            res = 0.0
            for (k in 0 until samplesPerEpoch) {
                val i = randMax(fbH.size)
                val head = fbH[i]
                val tail = fbL[i]
                val relation = fbR[i]
                val corruptTail = randMax(1000) < 1000.0 * tailProbability(relation)
                val (replacement, replaceTail) = sampleNegative(head, tail, relation, corruptTail, vectors.size) ?: continue
                val negativeHead = if (replaceTail) head else replacement
                val negativeTail = if (replaceTail) replacement else tail

                trainKb(head, tail, relation, negativeHead, negativeTail, relation)
                // Shared vectors may occur in several positions of the same triple.
                norm(relationVec[relation])
                norm(vectors[head])
                norm(vectors[tail])
                norm(vectors[replacement])
            }
            logger.info("epoch:$epoch $res")
        }
    }

    private fun calcSum(
        e1: Int,
        e2: Int,
        rel: Int,
    ): Double {
        var sum = 0.0
        val vectors = trainingEntityVec
        if (l1Flag) {
            for (ii in 0 until n)
                sum += Math.abs(vectors[e2][ii] - vectors[e1][ii] - relationVec[rel][ii])
        } else {
            for (ii in 0 until n)
                sum += Math.pow(vectors[e2][ii] - vectors[e1][ii] - relationVec[rel][ii], 2.0)
        }
        return sum
    }

    private fun gradient(
        e1A: Int,
        e2A: Int,
        relA: Int,
        e1B: Int,
        e2B: Int,
        relB: Int,
    ) {
        val vectors = trainingEntityVec
        for (ii in 0 until n) {
            // Compute both gradients before changing any shared parameter.
            val positive = vectors[e2A][ii] - vectors[e1A][ii] - relationVec[relA][ii]
            val negative = vectors[e2B][ii] - vectors[e1B][ii] - relationVec[relB][ii]
            val positiveStep = rate * if (l1Flag) Math.signum(positive) else 2.0 * positive
            val negativeStep = rate * if (l1Flag) Math.signum(negative) else 2.0 * negative
            relationVec[relA][ii] += positiveStep
            vectors[e1A][ii] += positiveStep
            vectors[e2A][ii] -= positiveStep
            relationVec[relB][ii] -= negativeStep
            vectors[e1B][ii] -= negativeStep
            vectors[e2B][ii] += negativeStep
        }
    }

    private fun trainKb(
        e1A: Int,
        e2A: Int,
        relA: Int,
        e1B: Int,
        e2B: Int,
        relB: Int,
    ) {
        val sum1 = calcSum(e1A, e2A, relA)
        val sum2 = calcSum(e1B, e2B, relB)
        if (sum1 + margin > sum2) {
            res += margin + sum1 - sum2
            gradient(e1A, e2A, relA, e1B, e2B, relB)
        }
    }
}
