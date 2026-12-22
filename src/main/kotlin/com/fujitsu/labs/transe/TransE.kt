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
import org.nd4j.linalg.ops.transforms.Transforms
import kotlin.system.measureTimeMillis

/**
 * TransEを用いた学習、予測を行うクラス.
 * @author ugai@fujitsu.com
 */
open class TransE : Embedding {
    private val logger = KotlinLogging.logger {}

    private val leftEntity: MutableMap<Int, MutableMap<Int, Int>> = mutableMapOf()
    private val rightEntity: MutableMap<Int, MutableMap<Int, Int>> = mutableMapOf()
    private val leftNum: MutableMap<Int, Double?> = mutableMapOf()
    private val rightNum: MutableMap<Int, Double?> = mutableMapOf()

    protected open val trainingEntityVec: Array<DoubleArray>
        get() = entityVec

    constructor(fileName: String) : super(fileName)
    constructor() : super()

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
        //    val r = vecA + vecR1
        val vecC = vecR1.sub(vecA)
        val map: MutableMap<String, Double> = mutableMapOf()
        runBlocking {
            relationMap.forEach {
                launch(Dispatchers.Default) {
                    val predict = Transforms.euclideanDistance(vecC, relationMap[it.key]!!)
                    synchronized(map) {
                        map[it.key] = predict
                    }
                }
            }
        }
        return map.toList().sortedBy { it.second }.associate { it.first to it.second }.toMap()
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
        //    val r = vecA + vecR1
        val vecC = vecR1!!.sub(vecA)
        val map: MutableMap<String, Double> = mutableMapOf()
        runBlocking {
            entityMap.forEach {
                launch(Dispatchers.Default) {
                    val predict = Transforms.euclideanDistance(vecC, entityMap[it.key]!!)
                    synchronized(map) {
                        map[it.key] = predict
                    }
                }
            }
        }
        return map.toList().sortedBy { it.second }.associate { it.first to it.second }.toMap()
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
        //    val r = vecA + vecR1
        val vecC = vecA!!.add(vecR1)
        val map: MutableMap<String, Double> = mutableMapOf()
        runBlocking {
            entityMap.forEach {
                launch(Dispatchers.Default) {
                    val predict = Transforms.euclideanDistance(vecC, entityMap[it.key]!!)
                    synchronized(map) {
                        map[it.key] = predict
                    }
                }
            }
        }
        return map.toList().sortedBy { it.second }.associate { it.first to it.second }.toMap()
    }

    override fun prepare(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): TransE {
        entity2id.clear()
        relation2id.clear()
        id2entity.clear()
        id2relation.clear()
        leftEntity.clear()
        rightEntity.clear()
        leftNum.clear()
        rightNum.clear()
        fbH.clear()
        fbL.clear()
        fbR.clear()
        ok.clear()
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
            if (!leftEntity.containsKey(relation2id[triple.third])) {
                leftEntity[relation2id[triple.third]!!] = mutableMapOf()
            }
            if (!leftEntity[relation2id[triple.third]]!!.containsKey(entity2id[triple.first])) {
                leftEntity[relation2id[triple.third]]!!.set(entity2id[triple.first]!!, 0)
            }
            leftEntity[relation2id[triple.third]]!!.set(
                entity2id[triple.first]!!,
                leftEntity[relation2id[triple.third]]!!.get(entity2id[triple.first])!! + 1,
            )
            if (!rightEntity.containsKey(relation2id[triple.third])) {
                rightEntity.put(relation2id[triple.third]!!, mutableMapOf())
            }
            if (!rightEntity[relation2id[triple.third]]!!.containsKey(entity2id[triple.second])) {
                rightEntity[relation2id[triple.third]]!!.set(entity2id[triple.second]!!, 0)
            }
            rightEntity[relation2id[triple.third]]?.put(
                entity2id[triple.second]!!,
                rightEntity[relation2id[triple.third]]!!.get(entity2id[triple.second])!! + 1,
            )
            add(entity2id[triple.first]!!, entity2id[triple.second]!!, relation2id[triple.third]!!)
        }
        runBlocking {
            launch(Dispatchers.Default) {
                for (i in 0 until relationNum) {
                    var sum1 = 0.0
                    var sum2 = 0.0
                    for (value in leftEntity[i].orEmpty().values) {
                        sum1++
                        sum2 += value
                    }
                    leftNum.put(i, if (sum1 == 0.0) 1.0 else sum2 / sum1)
                }
            }
            launch(Dispatchers.Default) {
                for (i in 0 until relationNum) {
                    var sum1 = 0.0
                    var sum2 = 0.0
                    for (value in rightEntity[i].orEmpty().values) {
                        sum1++
                        sum2 += value
                    }
                    rightNum.put(i, if (sum1 == 0.0) 1.0 else sum2 / sum1)
                }
            }
        }
        logger.info("relationNum=$relationNum")
        logger.info("entityNum=$entityNum")
        return this
    }

    override fun run() {
        logger.info("Start Initializing")
        val timeElapsed = measureTimeMillis { initializeVectors() }
        entityNdMap0 = emptyMap()
        relationNdMap0 = emptyMap()
        logger.info("End Initializing (${timeElapsed}ms)")
        train()
    }

    protected fun randomVector(): DoubleArray =
        DoubleArray(n) {
            randn(0.0, 1.0 / n, -6.0 / Math.sqrt(n.toDouble()), 6.0 / Math.sqrt(n.toDouble()))
        }.also { norm(it) }

    protected open fun initializeVectors() {
        entityVec = Array(entityNum) { randomVector() }
        relationVec = Array(relationNum) { randomVector() }
    }

    protected open fun samplesPerEpoch(): Int = fbH.size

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
                val probability =
                    if (method == 0) {
                        500.0
                    } else {
                        1000.0 * rightNum[relation]!! / (rightNum[relation]!! + leftNum[relation]!!)
                    }
                val corruptTail = randMax(1000) < probability
                val initial = negativeEntity(head, tail, relation, corruptTail)
                val replaceTail = if (initial == null) !corruptTail else corruptTail
                val replacement = initial ?: negativeEntity(head, tail, relation, replaceTail) ?: continue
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

    internal fun negativeEntity(
        head: Int,
        tail: Int,
        relation: Int,
        corruptTail: Boolean,
    ): Int? {
        val size = trainingEntityVec.size
        repeat(minOf(size, 32)) {
            val candidate = randMax(size)
            if (!isKnownCorruption(head, tail, relation, candidate, corruptTail)) return candidate
        }
        val start = randMax(size)
        for (offset in 0 until size) {
            val candidate = (start + offset) % size
            if (!isKnownCorruption(head, tail, relation, candidate, corruptTail)) return candidate
        }
        return null
    }

    private fun isKnownCorruption(
        head: Int,
        tail: Int,
        relation: Int,
        replacement: Int,
        corruptTail: Boolean,
    ): Boolean =
        if (corruptTail) {
            ok.contains(Triple(head, relation, replacement))
        } else {
            ok.contains(Triple(replacement, relation, tail))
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
