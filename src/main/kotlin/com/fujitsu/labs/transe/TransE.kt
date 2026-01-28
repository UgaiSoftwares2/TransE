/*
 * To change this license header, choose License Headers in Project Properties.
 * To change this template file, choose Tools | Templates
 * and open the template in the editor.
 */
package com.fujitsu.labs.transe

import io.github.oshai.kotlinlogging.KotlinLogging
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking

/**
 * TransEを用いた学習、予測を行うクラス.
 * @author ugai@fujitsu.com
 */
class TransE : Embedding {
    private val logger = KotlinLogging.logger {}

    private val leftEntity: MutableMap<Int, MutableMap<Int, Int>> = mutableMapOf()
    private val rightEntity: MutableMap<Int, MutableMap<Int, Int>> = mutableMapOf()
    private val leftNum: MutableMap<Int, Double?> = mutableMapOf()
    private val rightNum: MutableMap<Int, Double?> = mutableMapOf()

    private var relationTmp: Array<DoubleArray> = arrayOf()
    private var entityTmp: Array<DoubleArray> = arrayOf()

    constructor(fileName: String) : super(fileName)
    constructor() : super() {
        logger.debug { property.toString() }
    }

    override fun prepare(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): TransE {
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

        for (i in 0 until relationNum) {
            var sum1 = 0.0
            var sum2 = 0.0
            leftEntity[i]!!.forEach {
                sum1++
                sum2 += it.value
            }
            leftNum[i] = sum2 / sum1
        }
        for (i in 0 until relationNum) {
            var sum1 = 0.0
            var sum2 = 0.0
            rightEntity[i]!!.forEach {
                sum1++
                sum2 += it.value
            }
            rightNum[i] = sum2 / sum1
        }
        logger.info { "relationNum=$relationNum" }
        logger.info { "entityNum=$entityNum" }
        return this
    }

    override fun run() {
        relationVec = Array(relationNum) { DoubleArray(n) }
        entityVec = Array(entityNum) { DoubleArray(n) }
        for (i in 0 until relationNum) {
            for (ii in 0 until n) {
                relationVec[i][ii] = randn(0.0, 1.0 / n, -6.0 / Math.sqrt(n.toDouble()), 6.0 / Math.sqrt(n.toDouble()))
            }
            norm(relationVec[i])
        }
        for (i in 0 until entityNum) {
            for (ii in 0 until n) {
                entityVec[i][ii] = randn(0.0, 1.0 / n, -6.0 / Math.sqrt(n.toDouble()), 6.0 / Math.sqrt(n.toDouble()))
            }
            norm(entityVec[i])
        }
        bfgs()
    }

    private fun bfgs() {
        logger.info { "BFGS:" }
        res = 0.0
        val batchsize = fbH.size / nbatches
        logger.debug { "batchsize: $batchsize" }
        for (epoch in 0 until nepoch) {
            res = 0.0
            for (batch in 0 until nbatches) {
                relationTmp = relationVec.clone()
                entityTmp = entityVec.clone()
                for (k in 0 until batchsize) {
                    val i = randMax(fbH.size)
                    var j = randMax(entityNum)
                    var pr = 500.0
                    if (method != 0) {
                        pr = 1000.0 * rightNum[fbR[i]]!! / (rightNum[fbR[i]]!! + leftNum[fbR[i]]!!)
                    }
                    if (randMax(1000) < pr) {
                        while (ok.contains(Triple(fbH[i], fbR[i], j))) {
                            j = randMax(entityNum)
                        }
                        trainKb(fbH[i], fbL[i], fbR[i], fbH[i], j, fbR[i])
                    } else {
                        while (ok.contains(Triple(j, fbR[i], fbL[i]))) {
                            j = randMax(entityNum)
                        }
                        trainKb(fbH[i], fbL[i], fbR[i], j, fbL[i], fbR[i])
                    }
                    norm(relationTmp[fbR[i]])
                    norm(entityTmp[fbH[i]])
                    norm(entityTmp[fbL[i]])
                    norm(entityTmp[j])
                }
                relationVec = relationTmp
                entityVec = entityTmp
            }
            logger.info { "epoch:$epoch $res" }
        }
    }

    private fun calcSum(
        e1: Int,
        e2: Int,
        rel: Int,
    ): Double {
        var sum = 0.0
        if (l1Flag) {
            for (ii in 0 until n) {
                sum += Math.abs(entityVec[e2][ii] - entityVec[e1][ii] - relationVec[rel][ii])
            }
        } else {
            for (ii in 0 until n) {
                sum += Math.pow(entityVec[e2][ii] - entityVec[e1][ii] - relationVec[rel][ii], 2.0)
            }
        }
        return sum
    }

    private fun gradient(
        e1_a: Int,
        e2_a: Int,
        rel_a: Int,
        e1_b: Int,
        e2_b: Int,
        rel_b: Int,
    ) {
        for (ii in 0 until n) {
            var x = 2.0 * (entityVec[e2_a][ii] - entityVec[e1_a][ii] - relationVec[rel_a][ii])
            if (l1Flag) {
                if (x > 0) {
                    x = 1.0
                } else {
                    x = -1.0
                }
            }
            relationTmp[rel_a][ii] -= -1.0 * rate * x
            entityTmp[e1_a][ii] -= -1.0 * rate * x
            entityTmp[e2_a][ii] += -1.0 * rate * x
            x = 2.0 * (entityVec[e2_b][ii] - entityVec[e1_b][ii] - relationVec[rel_b][ii])
            if (l1Flag) {
                if (x > 0) {
                    x = 1.0
                } else {
                    x = -1.0
                }
            }
            relationTmp[rel_b][ii] -= rate * x
            entityTmp[e1_b][ii] -= rate * x
            entityTmp[e2_b][ii] += rate * x
        }
    }

    private fun trainKb(
        e1_a: Int,
        e2_a: Int,
        rel_a: Int,
        e1_b: Int,
        e2_b: Int,
        rel_b: Int,
    ) {
        val sum1 = calcSum(e1_a, e2_a, rel_a)
        val sum2 = calcSum(e1_b, e2_b, rel_b)
        if (sum1 + margin > sum2) {
            res += margin + sum1 - sum2
            gradient(e1_a, e2_a, rel_a, e1_b, e2_b, rel_b)
        }
    }
}
