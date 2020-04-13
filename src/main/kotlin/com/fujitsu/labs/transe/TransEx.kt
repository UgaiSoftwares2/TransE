/*
 * To change this license header, choose License Headers in Project Properties.
 * To change this template file, choose Tools | Templates
 * and open the template in the editor.
 */
package com.fujitsu.labs.transe

import kotlin.system.measureTimeMillis
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import mu.KotlinLogging
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.ObjectInputStream
import java.io.ObjectOutputStream

/**
 * TransEを用いた学習、予測を行うクラス.
 * @author ugai@fujitsu.com
 */
class TransEx : EmbeddingEx {

    private val logger = KotlinLogging.logger {}

    private val leftEntity: MutableMap<Int, MutableMap<Int, Int>> = mutableMapOf()
    private val rightEntity: MutableMap<Int, MutableMap<Int, Int>> = mutableMapOf()
    private val leftNum: MutableMap<Int, Double?> = mutableMapOf()
    private val rightNum: MutableMap<Int, Double?> = mutableMapOf()

    private var relationTmp: Array<DoubleArray> = arrayOf()
    private var entityTmp: Array<DoubleArray> = arrayOf()

    constructor(fileName: String) : super(fileName)
    constructor() : super()

    /**
     * ヘッドとテールからリレーションを予測するメソッド.
     */
    override fun predictRelation0(head: String, tail: String): Map<String, Double> {
        val vecAA = entityVec[entity2id[head]!!]
        val vecRR = entityVec[entity2id[tail]!!]
        val vecCC = arraySub(vecRR, vecAA)
        //    val r = Tail - Head
        val map: MutableMap<String, Double> = mutableMapOf()
        runBlocking {
            relationVec.forEachIndexed { index, value ->
                launch(Dispatchers.Default) {
                    val distance = euc.d(vecCC, value)
                    synchronized(map) {
                        map[id2relation[index]!!] = distance
                    }
                }
            }
        }
        return map.toList().sortedBy { it.second }.associate { it.first to it.second }.toMap()
    }

    /**
     * リレーションとテールからヘッドを予測するメソッド.
     */
    override fun predictHead0(relation: String, tail: String): Map<String, Double> {
        val vecAA = relationVec[relation2id[relation]!!]
        val vecRR = entityVec[entity2id[tail]!!]
        val vecCC = arraySub(vecRR, vecAA)
        //    val Head = Tail - Relation
        val map: MutableMap<String, Double> = mutableMapOf()

        runBlocking {
            entityVec.forEachIndexed { index, value ->
                launch(Dispatchers.Default) {
                    val distance = euc.d(vecCC, value)
                    synchronized(map) {
                       map[id2entity[index]!!] = distance
                    }
                }
            }
        }
        return map.toList().sortedBy { it.second }.associate { it.first to it.second }.toMap()
    }

    /**
     * 3つ組がナレッジグラフに含まれていそうかどうか予測する
     */
    override fun classify(head: String, relation: String, tail: String, score: Double): Boolean {
        val vecH = entityVec[entity2id[head]!!]
        val vecR = relationVec[relation2id[relation]!!]
        val vecT = entityVec[entity2id[tail]!!]
        val distance = euc.d(vecT, arrayAdd(vecH, vecR))
        logger.debug("Distance: $distance")
        return (distance < score)
    }

    /**
     * scoreより近いものでナレッジグラフを作成する
     */
    fun constructKG(score: Double): List<Triple<String, String, String>> {
        val ret: MutableList<Triple<String, String, String>> = mutableListOf()
        runBlocking {
            entityVec.forEachIndexed { indexH, vecH ->
                launch(Dispatchers.Default) {
                    relationVec.forEachIndexed { indexR, vecR ->
                        entityVec.forEachIndexed { indexT, vecT ->
                            if (indexT != indexH) {
                                val distance = euc.d(vecT, arrayAdd(vecH, vecR))
                                if (distance < score) {
                                    logger.debug("Distance: $distance")
                                    synchronized(ret) {
                                        ret.add(Triple(id2entity[indexH]!!, id2relation[indexR]!!, id2entity[indexT]!!))
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        return (ret)
    }

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     */
    override fun predictTail0(head: String, relation: String): Map<String, Double> {
        val vecA = entityVec[entity2id[head]!!]
        val vecR1 = relationVec[relation2id[relation]!!]
        //    val Tail = Head + Relation
        val vecC = arrayAdd(vecA, vecR1)
        val map: MutableMap<String, Double> = mutableMapOf()
        runBlocking {
            entityVec.forEachIndexed { index, value ->
                launch(Dispatchers.Default) {
                    val predict = euc.d(vecC, value)
                    synchronized(map) {
                        map[id2entity[index]!!] = predict
                    }
                }
            }
        }
        return map.toList().sortedBy { it.second }.associate { it.first to it.second }.toMap()
    }

    override fun prepare(entities: List<String>, relations: List<String>, triples: List<Triple<String, String, String>>): TransEx {
        this.entities = entities
        this.relations = relations
        runBlocking {
            launch(Dispatchers.Default) {
                entities.forEachIndexed { index, entity ->
                    entity2id[entity] = index
                    id2entity[index] = entity
                }
                entityNum = entities.size
            }
            launch(Dispatchers.Default) {
                relations.forEachIndexed { index, relation ->
                    relation2id[relation] = index
                    id2relation[index] = relation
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
            leftEntity[relation2id[triple.third]]!!.set(entity2id[triple.first]!!,
                    leftEntity[relation2id[triple.third]]!!.get(entity2id[triple.first])!! + 1)
            if (!rightEntity.containsKey(relation2id[triple.third]))
                rightEntity.put(relation2id[triple.third]!!, mutableMapOf())
            if (!rightEntity[relation2id[triple.third]]!!.containsKey(entity2id[triple.second])) {
                rightEntity[relation2id[triple.third]]!!.set(entity2id[triple.second]!!, 0)
            }
            rightEntity[relation2id[triple.third]]?.put(entity2id[triple.second]!!,
                    rightEntity[relation2id[triple.third]]!!.get(entity2id[triple.second])!! + 1)
            add(entity2id[triple.first]!!, entity2id[triple.second]!!, relation2id[triple.third]!!)
        }
        runBlocking {
            launch(Dispatchers.Default) {
                for (i in 0 until relationNum) {
                    var sum1 = 0.0
                    var sum2 = 0.0
                    for (value in leftEntity[i]!!.values) {
                        sum1++
                        sum2 += value
                    }
                    leftNum.put(i, sum2 / sum1)
                }
            }
            launch(Dispatchers.Default) {
                for (i in 0 until relationNum) {
                    var sum1 = 0.0
                    var sum2 = 0.0
                    for (value in rightEntity[i]!!.values) {
                        sum1++
                        sum2 += value
                    }
                    rightNum.put(i, sum2 / sum1)
                }
            }
        }
        logger.info("relationNum=$relationNum")
        logger.info("entityNum=$entityNum")
        return this
    }

    override fun run() {
        logger.info("Start Initializing")
        val timeElapsed = measureTimeMillis {
            relationVec = Array(relationNum) { DoubleArray(n) }
            entityVec = Array(entityNum) { DoubleArray(n) }
            runBlocking {
                launch(Dispatchers.Default) {
                    relationVec.forEach {
                        for (ii in 0 until n) {
                            it[ii] = randn(0.0, 1.0 / n, -6.0 / Math.sqrt(n.toDouble()), 6.0 / Math.sqrt(n.toDouble()))
                        }
                        norm(it)
                    }
                    logger.info { "Relations initialization is finished." }
                }
                for (i in 0 until (entityNum / initbatch) + 1) {
                    launch(Dispatchers.Default) {
                        for (j in i * initbatch until (i + 1) * initbatch - 1) {
                            if (j >= entityNum) break
                            val eV = entityVec[j]
                            for (ii in 0 until n) {
                                eV[ii] = randn(0.0, 1.0 / n, -6.0 / Math.sqrt(n.toDouble()), 6.0 / Math.sqrt(n.toDouble()))
                            }
                            norm(eV)
                        }
                    }
                }
            }
        }
        logger.info("End Initializing (${timeElapsed}ms)")
        bfgs()
    }

    override fun getHeadDistance(head: Int, relation: Int, tail: Int): Double {
        val vecAA = relationVec[relation]
        val vecRR = entityVec[tail]
        val vecCC = arraySub(vecRR, vecAA)
        return euc.d(vecCC, entityVec[head])
    }

    private fun bfgs() {
        logger.info("Start BFGS")
        res = 0.0
        val sizeOfTriple = trainData.size
        val trainList = trainData.toList()
        val batchsize = sizeOfTriple / nbatches
        logger.info("batchsize: $batchsize")
        for (epoch in 0 until nepoch) {
            res = 0.0
            for (batch in 0 until nbatches) {
                relationTmp = relationVec.clone()
                entityTmp = entityVec.clone()
                for (k in 0 until batchsize) {
                    var i = randMax(sizeOfTriple)
                    val target = trainList[i]
                    if (target.second == 2) {
                        var j = randMax(entityNum)
                        if (randMax(2) == 0) {
                            while (ok.contains(Triple(target.first.first, target.first.second, j)) || j == target.first.first) {
                                j = randMax(entityNum)
                            }
                            logger.debug("Learn O0 : $j")
                            trainKb(target.first.first, target.first.third, target.first.second, 1)
                            trainKb(target.first.first, j, target.first.second, 0)
                        } else {
                            while (ok.contains(Triple(j, target.first.second, target.first.third)) || j == target.first.third) {
                                j = randMax(entityNum)
                            }
                            logger.debug("Learn O1 : $j")
                            trainKb(target.first.first, target.first.third, target.first.second, 1)
                            trainKb(j, target.first.third, target.first.second, 0)
                        }
                        norm(relationTmp[target.first.second])
                        norm(entityTmp[target.first.first])
                        norm(entityTmp[target.first.third])
                        norm(entityTmp[j])
                    } else {
                        trainKb(target.first.first, target.first.third, target.first.second, target.second)
                        norm(relationTmp[target.first.second])
                        norm(entityTmp[target.first.first])
                        norm(entityTmp[target.first.third])
                    }
                }
                relationVec = relationTmp.clone()
                entityVec = entityTmp.clone()
            }
            logger.info("epoch:$epoch $res")
        }
    }

    private fun calcSum(e1: Int, e2: Int, rel: Int): Double {
        var sum = 0.0
        if (l1Flag) {
            for (ii in 0 until n)
                sum += Math.abs(entityVec[e2][ii] - entityVec[e1][ii] - relationVec[rel][ii])
        } else {
            for (ii in 0 until n)
                sum += Math.pow(entityVec[e2][ii] - entityVec[e1][ii] - relationVec[rel][ii], 2.0)
        }
        return sum
    }

    private fun gradient(e1A: Int, e2A: Int, relA: Int, flag: Boolean) {
        for (ii in 0 until n) {
            if (flag) {
                var x = 2.0 * (entityVec[e2A][ii] - entityVec[e1A][ii] - relationVec[relA][ii])
                if (l1Flag)
                    if (x > 0)
                        x = 1.0
                    else
                        x = -1.0
                relationTmp[relA][ii] -= -1.0 * rate * x
                entityTmp[e1A][ii] -= -1.0 * rate * x
                entityTmp[e2A][ii] += -1.0 * rate * x
            } else {
                var x = 2.0 * (entityVec[e2A][ii] - entityVec[e1A][ii] - relationVec[relA][ii])
                if (l1Flag)
                    if (x > 0)
                        x = 1.0
                    else
                        x = -1.0
                relationTmp[relA][ii] -= rate * x
                entityTmp[e1A][ii] -= rate * x
                entityTmp[e2A][ii] += rate * x
            }
        }
    }

    private fun trainKb(e1A: Int, e2A: Int, relA: Int, flag: Int) {
        val sum1 = calcSum(e1A, e2A, relA)
        if (flag == 1 && sum1 > 0.005) {
            gradient(e1A, e2A, relA, true)
            res = res + sum1
        } else if (flag == 0 && sum1 < margin) {
            gradient(e1A, e2A, relA, false)
            res = res + (margin - sum1)
        }
    }

    /**
     * 学習したベクトルをファイルに保存する.
     * @param fileName 保存するファイル名.
     */
    override fun saveVectors(fileName: String) {
        val oos = ObjectOutputStream(FileOutputStream(fileName))
        oos.writeObject(entityVec)
        oos.writeObject(relationVec)
        oos.writeObject(id2entity)
        oos.writeObject(id2relation)
        oos.writeObject(entity2id)
        oos.writeObject(relation2id)
        oos.close()
    }

    /**
     * 学習済みベクトルを読み込む.
     */
    override fun loadVectors(fileName: String) {
        val oos = ObjectInputStream(FileInputStream(fileName))
        var x = oos.readObject()
        when (x) {
            is Array<*> -> entityVec = x as Array<DoubleArray>
        }
        x = oos.readObject()
        when (x) {
            is Array<*> -> relationVec = x as Array<DoubleArray>
        }
        x = oos.readObject()
        when (x) {
            is MutableMap<*, *> -> id2entity = x as MutableMap<Int, String>
        }
        x = oos.readObject()
        when (x) {
            is MutableMap<*, *> -> id2relation = x as MutableMap<Int, String>
        }
        x = oos.readObject()
        when (x) {
            is MutableMap<*, *> -> entity2id = x as MutableMap<String, Int>
        }
        x = oos.readObject()
        when (x) {
            is MutableMap<*, *> -> relation2id = x as MutableMap<String, Int>
        }
        oos.close()
    }
}
