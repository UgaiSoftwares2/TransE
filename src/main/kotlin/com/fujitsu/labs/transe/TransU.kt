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
import smile.neighbor.KDTree
import smile.neighbor.LSH
import smile.neighbor.Neighbor
import org.nd4j.linalg.ops.transforms.Transforms
import kotlin.system.measureTimeMillis

/**
 * TransEを用いた学習、予測を行うクラス.
 * @author ugai@fujitsu.com
 */
class TransU : Embedding {

    private val logger = KotlinLogging.logger {}

    private val leftEntity: MutableMap<Int, MutableMap<Int, Int>> = mutableMapOf()
    private val rightEntity: MutableMap<Int, MutableMap<Int, Int>> = mutableMapOf()
    private val leftNum: MutableMap<Int, Double?> = mutableMapOf()
    private val rightNum: MutableMap<Int, Double?> = mutableMapOf()

    private var entityTmp: Array<DoubleArray> = arrayOf()

    constructor(fileName: String) : super(fileName)
    constructor() : super()

    override fun getRelationTree(): KDTree<String> {
        synchronized(lockR) {
            if (relationTree0 == null) {
                val relVec = Array(relationNum) { DoubleArray(n) }
                relations!!.forEachIndexed { index, item ->
                    relVec[index] = entityVec[entity2id[item]!!]
                }
                relationTree0 = KDTree(relVec, relations!!.toTypedArray())
            }
        }
        return relationTree0!!
    }


    /**
     * ヘッドとテールからリレーションを予測するメソッド.
     */
    override fun predictRelation0(head: String, tail: String): Map<String, Double> {
        val vecA = entityVec[entity2id[head]!!]
        val vecR1 = entityVec[entity2id[tail]!!]
        //    val r = vecA + vecR1
        val vecC = arraySub(vecR1, vecA)
        val entityTree = getRelationTree()
        val ret: MutableList<Neighbor<DoubleArray, String>> = mutableListOf()
        entityTree.range(vecC, 10.0, ret)
        val ret0 = ret.sortedBy { it.distance }.associate { it.value to it.distance }.toMutableMap()
        ret0.remove(head)
        ret0.remove(tail)
        return ret0
    }

    /**
     * ヘッドとテールからリレーションを予測するメソッド.
     */
    override fun predictRelation(head: String, tail: String, score: Double): Map<String, Double> {
        val vecA = entityVec[entity2id[head]!!]
        val vecR1 = entityVec[entity2id[tail]!!]
        //    val r = vecA + vecR1
        val vecC = arraySub(vecR1, vecA)
        val entityTree = getRelationTree()
        val ret: MutableList<Neighbor<DoubleArray, String>> = mutableListOf()
        entityTree.range(vecC, score, ret)
        val ret0 = ret.sortedBy { it.distance }.associate { it.value to it.distance }.toMutableMap()
        ret0.remove(head)
        ret0.remove(tail)
        return ret0
    }

    /**
     * リレーションとテールからヘッドを予測するメソッド.
     */
    override fun predictHead0(relation: String, tail: String): Map<String, Double> {
        val vecA = entityVec[entity2id[relation]!!]
        val vecR1 = entityVec[entity2id[tail]!!]
        //    val r = vecA + vecR1
        val vecC = arraySub(vecR1, vecA)
        val entityTree = getEntityTree()
        val ret: MutableList<Neighbor<DoubleArray, String>> = mutableListOf()
        entityTree.range(vecC, 10.0, ret)
        val ret0 = ret.sortedBy { it.distance }.associate { it.value to it.distance }.toMutableMap()
        ret0.remove(relation)
        ret0.remove(tail)
        return ret0
    }

    /**
     * リレーションとテールからヘッドを予測するメソッド.
     */
    override fun predictHead(relation: String, tail: String, score: Double): Map<String, Double> {
        val vecA = entityVec[entity2id[relation]!!]
        val vecR1 = entityVec[entity2id[tail]!!]
        //    val r = vecA + vecR1
        val vecC = arraySub(vecR1, vecA)
        val entityTree = getEntityTree()
        val ret: MutableList<Neighbor<DoubleArray, String>> = mutableListOf()
        entityTree.range(vecC, score, ret)
        val ret0 = ret.sortedBy { it.distance }.associate { it.value to it.distance }.toMutableMap()
        ret0.remove(relation)
        ret0.remove(tail)
        return ret0
    }

    override fun classify(head: String, relation: String, tail: String, score: Double): Boolean {
        val entityMap = getEntityNdMap()
        val relationMap = getRelationNdMap()
        val vecH = entityMap[head]
        val vecR = relationMap[relation]
        val vecT = entityMap[tail]
        val distance = Transforms.cosineDistance(vecT!!, vecH!!.add(vecR))
        logger.debug("Distance: $distance")
        return (distance < score)
    }

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     */
    override fun predictTail0(head: String, relation: String): Map<String, Double> {
        val vecA = entityVec[entity2id[relation]!!]
        val vecR1 = entityVec[entity2id[head]!!]
        //    val r = vecA + vecR1
        val vecC = arrayAdd(vecA, vecR1)
        val entityTree = getEntityTree()
        val ret: MutableList<Neighbor<DoubleArray, String>> = mutableListOf()
        entityTree.range(vecC, 10.0, ret)
        val ret0 = ret.sortedBy { it.distance }.associate { it.value to it.distance }.toMutableMap()
        ret0.remove(relation)
        ret0.remove(head)
        return ret0
    }

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     */
    override fun predictTail(head: String, relation: String, score: Double): Map<String, Double> {
        val vecA = entityVec[entity2id[relation]!!]
        val vecR1 = entityVec[entity2id[head]!!]
        //    val r = vecA + vecR1
        val vecC = arrayAdd(vecA, vecR1)
        val entityTree = getEntityTree()
        val ret: MutableList<Neighbor<DoubleArray, String>> = mutableListOf()
        entityTree.range(vecC, score, ret)
        val ret0 = ret.sortedBy { it.distance }.associate { it.value to it.distance }.toMutableMap()
        ret0.remove(relation)
        ret0.remove(head)
        return ret0
    }

    override fun prepare(entities: List<String>, relations: List<String>, triples: List<Triple<String, String, String>>): TransU {
        this.relations = relations
        for (i in 0 until entities.size) {
            entity2id[entities[i]] = i
            id2entity[i] = entities[i]
        }
        entityNum = entities.size
        for (i in 0 until relations.size) {
            if (!entity2id.contains(relations[i])) {
                val max = entity2id.size
                entity2id[relations[i]] = max
                id2entity[max] = relations[i]
            }
        }
        relationNum = relations.size
        this.entities = entity2id.keys.toList()

        for (triple in triples) {
            if (!leftEntity.containsKey(entity2id[triple.third])) {
                leftEntity[entity2id[triple.third]!!] = mutableMapOf()
            }
            if (!leftEntity[entity2id[triple.third]]!!.containsKey(entity2id[triple.first])) {
                leftEntity[entity2id[triple.third]]!!.set(entity2id[triple.first]!!, 0)
            }
            leftEntity[entity2id[triple.third]]!!.set(entity2id[triple.first]!!,
                    leftEntity[entity2id[triple.third]]!!.get(entity2id[triple.first])!! + 1)
            if (!rightEntity.containsKey(entity2id[triple.third]))
                rightEntity.put(entity2id[triple.third]!!, mutableMapOf())
            if (!rightEntity[entity2id[triple.third]]!!.containsKey(entity2id[triple.second])) {
                rightEntity[entity2id[triple.third]]!!.set(entity2id[triple.second]!!, 0)
            }
            rightEntity[entity2id[triple.third]]?.put(entity2id[triple.second]!!,
                    rightEntity[entity2id[triple.third]]!!.get(entity2id[triple.second])!! + 1)
            add(entity2id[triple.first]!!, entity2id[triple.second]!!, entity2id[triple.third]!!)
        }
        runBlocking {
            launch(Dispatchers.Default) {
                for (i in 0 until relationNum) {
                    var sum1 = 0.0
                    var sum2 = 0.0
                    for (value in leftEntity[entity2id[relations[i]]]!!.values) {
                        sum1++
                        sum2 += value
                    }
                    leftNum.put(entity2id[relations[i]]!!, sum2 / sum1)
                }
            }
            launch(Dispatchers.Default) {
                for (i in 0 until relationNum) {
                    var sum1 = 0.0
                    var sum2 = 0.0
                    for (value in rightEntity[entity2id[relations[i]]]!!.values) {
                        sum1++
                        sum2 += value
                    }
                    rightNum.put(entity2id[relations[i]]!!, sum2 / sum1)
                }
            }
        }
        logger.info("relationNum=$relationNum")
        logger.info("entityNum=$entityNum")
        return this
    }

    override fun run() {
        logger.info("Start Initializing")
        var timeElapsed = measureTimeMillis {
            entityVec = Array(entity2id.size) { DoubleArray(n) }
            for (i in 0 until entity2id.size) {
                for (ii in 0 until n) {
                    entityVec[i][ii] = randn(0.0, 1.0 / n, -6.0 / Math.sqrt(n.toDouble()), 6.0 / Math.sqrt(n.toDouble()))
                }
                norm(entityVec[i])
            }
        }
        logger.info("End Initializing (${timeElapsed}ms)")
        bfgs()
    }

    private fun bfgs() {
        logger.info("Start BFGS")
        res = 0.0
        val batchsize = fbH.size / nbatches
        logger.info("batchsize: $batchsize")
        for (epoch in 0 until nepoch) {
            res = 0.0
            for (batch in 0 until nbatches) {
                entityTmp = entityVec.clone()
                for (k in 0 until batchsize) {
                    val i = randMax(fbH.size)
                    var j = randMax(entityNum)
                    var pr = 500.0
                    if (method != 0)
                        pr = 1000.0 * rightNum[fbR[i]]!! / (rightNum[fbR[i]]!! + leftNum[fbR[i]]!!)
                    if (randMax(1000) < pr) {
                        while (ok.contains(Triple(fbH[i], fbR[i], j))) {
                            j = randMax(entityNum)
                        }
                        trainKb(fbH[i], fbL[i], fbR[i], fbH[i], j, fbR[i])
                    } else {
                        while (ok.contains(Triple(j, fbR[i], fbL[i])))
                            j = randMax(entityNum)
                        trainKb(fbH[i], fbL[i], fbR[i], j, fbL[i], fbR[i])
                    }
                    norm(entityTmp[fbR[i]])
                    norm(entityTmp[fbH[i]])
                    norm(entityTmp[fbL[i]])
                    norm(entityTmp[j])
                }
                entityVec = entityTmp
            }
            logger.info("epoch:$epoch $res")
        }
    }

    private fun calcSum(e1: Int, e2: Int, rel: Int): Double {
        var sum = 0.0
        if (l1Flag) {
            for (ii in 0 until n)
                sum += Math.abs(entityVec[e2][ii] - entityVec[e1][ii] - entityVec[rel][ii])
        } else {
            for (ii in 0 until n)
                sum += Math.pow(entityVec[e2][ii] - entityVec[e1][ii] - entityVec[rel][ii], 2.0)
        }
        return sum
    }

    private fun gradient(e1A: Int, e2A: Int, relA: Int, e1B: Int, e2B: Int, relB: Int) {
        for (ii in 0 until n) {
            var x = 2.0 * (entityVec[e2A][ii] - entityVec[e1A][ii] - entityVec[relA][ii])
            if (l1Flag)
                if (x > 0)
                    x = 1.0
                else
                    x = -1.0
            entityTmp[relA][ii] -= -1.0 * rate * x
            entityTmp[e1A][ii] -= -1.0 * rate * x
            entityTmp[e2A][ii] += -1.0 * rate * x
            x = 2.0 * (entityVec[e2B][ii] - entityVec[e1B][ii] - entityVec[relB][ii])
            if (l1Flag)
                if (x > 0)
                    x = 1.0
                else
                    x = -1.0
            entityTmp[relB][ii] -= rate * x
            entityTmp[e1B][ii] -= rate * x
            entityTmp[e2B][ii] += rate * x
        }
    }

    private fun trainKb(e1A: Int, e2A: Int, relA: Int, e1B: Int, e2B: Int, relB: Int) {
        val sum1 = calcSum(e1A, e2A, relA)
        val sum2 = calcSum(e1B, e2B, relB)
        if (sum1 + margin > sum2) {
            res += margin + sum1 - sum2
            gradient(e1A, e2A, relA, e1B, e2B, relB)
        }
    }
}
