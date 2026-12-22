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
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.ObjectInputStream
import java.io.ObjectOutputStream
import java.util.SplittableRandom
import java.util.concurrent.ThreadLocalRandom
import java.util.concurrent.atomic.DoubleAdder
import kotlin.system.measureTimeMillis

/**
 * TransEを用いた学習、予測を行うクラス.
 * @author ugai@fujitsu.com
 */
class TransE : Embedding {

    private val logger = KotlinLogging.logger {}

    private val leftEntity: MutableMap<Int, MutableMap<Int, Int>> = mutableMapOf()
    private val rightEntity: MutableMap<Int, MutableMap<Int, Int>> = mutableMapOf()
    private val leftNum: MutableMap<Int, Double> = mutableMapOf()
    private val rightNum: MutableMap<Int, Double> = mutableMapOf()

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
                    val score = euc.d(vecCC, value)
                    synchronized(map) {
                        map[id2relation[index]!!] = score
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
        //    val r = Tail - Head
        val map: MutableMap<String, Double> = mutableMapOf()
        runBlocking {
            entityVec.forEachIndexed { index, value ->
                launch(Dispatchers.Default) {
                    val score = euc.d(vecCC, value)
                    synchronized(map) {
                        map[id2entity[index]!!] = score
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
        logger.debug { "Distance: $distance" }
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
                            val distance = euc.d(vecT, arrayAdd(vecH, vecR))
                            if (distance < score) {
                                logger.debug { "Distance: $distance" }
                                synchronized(ret) {
                                    ret.add(Triple(id2entity[indexH]!!, id2relation[indexR]!!, id2entity[indexT]!!))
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
        //    val r = vecA + vecR1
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

    override fun prepare(entities: List<String>, relations: List<String>, triples: List<Triple<String, String, String>>): TransE {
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
            leftEntity[relation2id[triple.third]]!!.set(
                entity2id[triple.first]!!,
                leftEntity[relation2id[triple.third]]!!.get(entity2id[triple.first])!! + 1
            )
            if (!rightEntity.containsKey(relation2id[triple.third]))
                rightEntity.put(relation2id[triple.third]!!, mutableMapOf())
            if (!rightEntity[relation2id[triple.third]]!!.containsKey(entity2id[triple.second])) {
                rightEntity[relation2id[triple.third]]!!.set(entity2id[triple.second]!!, 0)
            }
            rightEntity[relation2id[triple.third]]?.put(
                entity2id[triple.second]!!,
                rightEntity[relation2id[triple.third]]!!.get(entity2id[triple.second])!! + 1
            )
            add(entity2id[triple.first]!!, entity2id[triple.second]!!, relation2id[triple.third]!!)
        }
        runBlocking {
            launch(Dispatchers.Default) {
                for (i in 0 until relationNum) {
                    leftNum.put(i, leftEntity[i]!!.values.average())
                }
            }
            launch(Dispatchers.Default) {
                for (i in 0 until relationNum) {
                    rightNum.put(i, rightEntity[i]!!.values.average())
                }
            }
        }
        logger.info { "relationNum=$relationNum" }
        logger.info { "entityNum=$entityNum" }
        return this
    }

    override fun run() {
        logger.info { "Start Initializing" }
        val timeElapsed = measureTimeMillis {
            relationVec = Array(relationNum) { DoubleArray(n) }
            entityVec = Array(entityNum) { DoubleArray(n) }
            runBlocking {
                launch(Dispatchers.Default) {
                    relationVec.forEach {
                        for (ii in 0 until n) {
                            it[ii] = randn(0.0, nInvert, -sixInvertNSqrt, sixInvertNSqrt)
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
                                eV[ii] = randn(0.0, nInvert, -sixInvertNSqrt, sixInvertNSqrt)
                            }
                            norm(eV)
                        }
                    }
                }
            }
        }
        logger.info { "End Initializing (${timeElapsed}ms)" }
        bfgs()
    }

    private fun bfgs() {
        logger.info { "Start BFGS" }
        val batchsize = fbH.size / nbatches
        logger.info { "batchsize: $batchsize" }
        val entityLocks = Array(entityNum) { Any() }
        val relationLocks = Array(relationNum) { Any() }
        val workers = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)
        val fbHArr = fbH.toIntArray()
        val fbLArr = fbL.toIntArray()
        val fbRArr = fbR.toIntArray()
        for (epoch in 0 until nepoch) {
            val resAdder = DoubleAdder()
            for (batch in 0 until nbatches) {
                relationTmp = relationVec.clone()
                entityTmp = entityVec.clone()
                val batchWorkers = kotlin.math.min(workers, batchsize.coerceAtLeast(1))
                val chunkSize = (batchsize + batchWorkers - 1) / batchWorkers
                runBlocking {
                    repeat(batchWorkers) { worker ->
                        launch(Dispatchers.Default) {
                            val localRand = SplittableRandom(ThreadLocalRandom.current().nextLong())
                            val start = worker * chunkSize
                            val end = kotlin.math.min(batchsize, start + chunkSize)
                            var localRes = 0.0
                            repeat(end - start) {
                                val i = localRand.nextInt(fbHArr.size)
                                var j = localRand.nextInt(entityNum)
                                var pr = 500.0
                                if (method != 0) {
                                    pr = 1000.0 * rightNum[fbRArr[i]]!! / (rightNum[fbRArr[i]]!! + leftNum[fbRArr[i]]!!)
                                }
                                val rel = fbRArr[i]
                                if (localRand.nextInt(1000) < pr) {
                                    while (ok.contains(Triple(fbHArr[i], fbRArr[i], j))) {
                                        j = localRand.nextInt(entityNum)
                                    }
                                    val e1A = fbHArr[i]
                                    val e2A = fbLArr[i]
                                    val e1B = fbHArr[i]
                                    val e2B = j
                                    localRes += withLocks(entityLocks, relationLocks, intArrayOf(e1A, e2A, e1B, e2B), rel) {
                                        val delta = trainKb(e1A, e2A, rel, e1B, e2B, rel)
                                        norm(relationTmp[rel])
                                        norm(entityTmp[e1A])
                                        norm(entityTmp[e2A])
                                        norm(entityTmp[e2B])
                                        delta
                                    }
                                } else {
                                    while (ok.contains(Triple(j, fbRArr[i], fbLArr[i]))) {
                                        j = localRand.nextInt(entityNum)
                                    }
                                    val e1A = fbHArr[i]
                                    val e2A = fbLArr[i]
                                    val e1B = j
                                    val e2B = fbLArr[i]
                                    localRes += withLocks(entityLocks, relationLocks, intArrayOf(e1A, e2A, e1B, e2B), rel) {
                                        val delta = trainKb(e1A, e2A, rel, e1B, e2B, rel)
                                        norm(relationTmp[rel])
                                        norm(entityTmp[e1A])
                                        norm(entityTmp[e2A])
                                        norm(entityTmp[e1B])
                                        delta
                                    }
                                }
                            }
                            if (localRes != 0.0) {
                                resAdder.add(localRes)
                            }
                        }
                    }
                }
                relationVec = relationTmp.clone()
                entityVec = entityTmp.clone()
            }
            res = resAdder.sum()
            logger.info { "epoch:$epoch $res" }
        }
    }

    private fun calcSum(e1: Int, e2: Int, rel: Int): Double {
        var sum = 0.0
        val e2Vec = entityVec[e2]
        val e1Vec = entityVec[e1]
        val relVec = relationVec[rel]
        if (l1Flag) {
            for (ii in 0 until n)
                sum += Math.abs(e2Vec[ii] - e1Vec[ii] - relVec[ii])
        } else {
            for (ii in 0 until n)
                sum += Math.pow(e2Vec[ii] - e1Vec[ii] - relVec[ii], 2.0)
        }
        return sum
    }

    private fun gradient(e1A: Int, e2A: Int, relA: Int, e1B: Int, e2B: Int, relB: Int) {
        val e2AVec = entityVec[e2A]
        val e1AVec = entityVec[e1A]
        val relAVec = relationVec[relA]
        val e2BVec = entityVec[e2B]
        val e1BVec = entityVec[e1B]
        val relBVec = relationVec[relB]
        val e2ATmp = entityTmp[e2A]
        val e1ATmp = entityTmp[e1A]
        val relATmp = relationTmp[relA]
        val e2BTmp = entityTmp[e2B]
        val e1BTmp = entityTmp[e1B]
        val relBTmp = relationTmp[relB]

        for (ii in 0 until n) {
            var x = 2.0 * (e2AVec[ii] - e1AVec[ii] - relAVec[ii])
            if (l1Flag)
                if (x > 0)
                    x = 1.0
                else
                    x = -1.0
            relATmp[ii] -= -1.0 * rate * x
            e1ATmp[ii] -= -1.0 * rate * x
            e2ATmp[ii] += -1.0 * rate * x
            x = 2.0 * (e2BVec[ii] - e1BVec[ii] - relBVec[ii])
            if (l1Flag)
                if (x > 0)
                    x = 1.0
                else
                    x = -1.0
            relBTmp[ii] -= rate * x
            e1BTmp[ii] -= rate * x
            e2BTmp[ii] += rate * x
        }
    }

    private fun trainKb(e1A: Int, e2A: Int, relA: Int, e1B: Int, e2B: Int, relB: Int): Double {
        val sum1 = calcSum(e1A, e2A, relA)
        val sum2 = calcSum(e1B, e2B, relB)
        if (sum1 + margin > sum2) {
            gradient(e1A, e2A, relA, e1B, e2B, relB)
            return margin + sum1 - sum2
        }
        return 0.0
    }

    private fun <T> withLocks(
        entityLocks: Array<Any>,
        relationLocks: Array<Any>,
        entityIds: IntArray,
        relationId: Int,
        action: () -> T
    ): T {
        val uniqueEntities = entityIds.distinct().sorted()
        fun lockEntityAt(index: Int): T {
            return if (index >= uniqueEntities.size) {
                synchronized(relationLocks[relationId]) {
                    action()
                }
            } else {
                synchronized(entityLocks[uniqueEntities[index]]) {
                    lockEntityAt(index + 1)
                }
            }
        }
        return lockEntityAt(0)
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
