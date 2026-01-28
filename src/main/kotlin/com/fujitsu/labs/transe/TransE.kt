/*
 * To change this license header, choose License Headers in Project Properties.
 * To change this template file, choose Tools | Templates
 * and open the template in the editor.
 */
package com.fujitsu.labs.transe

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import io.github.oshai.kotlinlogging.KotlinLogging
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.ObjectInputStream
import java.io.ObjectOutputStream
import kotlin.system.measureTimeMillis

/**
 * TransEを用いた学習、予測を行うクラス.
 * @author ugai@fujitsu.com
 */
class TransE : Embedding {
    private val logger = KotlinLogging.logger {}

    private data class TrainTriple(val h: Int, val r: Int, val t: Int)

    private var trainList: List<TrainTriple> = emptyList()
    private var trainHead: List<TrainTriple> = emptyList()
    private var trainTail: List<TrainTriple> = emptyList()
    private var lefHead: IntArray = intArrayOf()
    private var rigHead: IntArray = intArrayOf()
    private var lefTail: IntArray = intArrayOf()
    private var rigTail: IntArray = intArrayOf()
    private var leftMean: DoubleArray = doubleArrayOf()
    private var rightMean: DoubleArray = doubleArrayOf()
    private var freqRel: IntArray = intArrayOf()
    private var freqEnt: IntArray = intArrayOf()

    constructor(fileName: String) : super(fileName)
    constructor() : super()

    /**
     * ヘッドとテールからリレーションを予測するメソッド.
     */
    override fun predictRelation0(
        head: String,
        tail: String,
    ): Map<String, Double> {
        val vecAA = entityVec[entity2id[head]!!]
        val vecRR = entityVec[entity2id[tail]!!]
        val vecCC = arraySub(vecRR, vecAA)
        //    val r = Tail - Head
        val map: MutableMap<String, Double> = mutableMapOf()
        runBlocking {
            relationVec.forEachIndexed { index, value ->
                launch(predictionDispatcher) {
                    val eucVal = l1Distance(vecCC, value)
                    synchronized(map) {
                        map[id2relation[index]!!] = eucVal
                    }
                }
            }
        }
        return map
            .toList()
            .sortedBy { it.second }
            .associate { it.first to it.second }
            .toMap()
    }

    /**
     * リレーションとテールからヘッドを予測するメソッド.
     */
    override fun predictHead0(
        relation: String,
        tail: String,
    ): Map<String, Double> {
        val vecAA = relationVec[relation2id[relation]!!]
        val vecRR = entityVec[entity2id[tail]!!]
        val vecCC = arraySub(vecRR, vecAA)
        //    val r = Tail - Head
        val map: MutableMap<String, Double> = mutableMapOf()
        runBlocking {
            entityVec.forEachIndexed { index, value ->
                launch(predictionDispatcher) {
                    val eucVal = l1Distance(vecCC, value)
                    synchronized(map) {
                        map[id2entity[index]!!] = eucVal
                    }
                }
            }
        }
        return map
            .toList()
            .sortedBy { it.second }
            .associate { it.first to it.second }
            .toMap()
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
        val vecH = entityVec[entity2id[head]!!]
        val vecR = relationVec[relation2id[relation]!!]
        val vecT = entityVec[entity2id[tail]!!]
        val distance = l1Distance(vecT, arrayAdd(vecH, vecR))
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
                launch(predictionDispatcher) {
                    relationVec.forEachIndexed { indexR, vecR ->
                        entityVec.forEachIndexed { indexT, vecT ->
                            val distance = l1Distance(vecT, arrayAdd(vecH, vecR))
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
    override fun predictTail0(
        head: String,
        relation: String,
    ): Map<String, Double> {
        val vecA = entityVec[entity2id[head]!!]
        val vecR1 = relationVec[relation2id[relation]!!]
        //    val r = vecA + vecR1
        val vecC = arrayAdd(vecA, vecR1)
        val map: MutableMap<String, Double> = mutableMapOf()
        runBlocking {
            logger.info { "${entityVec.size}" }
            entityVec.forEachIndexed { index, value ->
                launch(predictionDispatcher) {
                    val predict = l1Distance(vecC, value)
                    synchronized(map) {
                        map[id2entity[index]!!] = predict
                    }
                }
            }
        }
        return map
            .toList()
            .sortedBy { it.second }
            .associate { it.first to it.second }
            .toMap()
    }

    override fun prepare(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): TransE {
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

        freqRel = IntArray(relationNum)
        freqEnt = IntArray(entityNum)
        trainList = triples.map { triple ->
            val h = entity2id[triple.first]!!
            val t = entity2id[triple.second]!!
            val r = relation2id[triple.third]!!
            freqEnt[h] += 1
            freqEnt[t] += 1
            freqRel[r] += 1
            add(h, t, r)
            TrainTriple(h, r, t)
        }
        trainHead = trainList.sortedWith(compareBy<TrainTriple> { it.h }.thenBy { it.r }.thenBy { it.t })
        trainTail = trainList.sortedWith(compareBy<TrainTriple> { it.t }.thenBy { it.r }.thenBy { it.h })
        lefHead = IntArray(entityNum)
        rigHead = IntArray(entityNum) { -1 }
        lefTail = IntArray(entityNum)
        rigTail = IntArray(entityNum) { -1 }
        for (i in 1 until trainList.size) {
            if (trainTail[i].t != trainTail[i - 1].t) {
                rigTail[trainTail[i - 1].t] = i - 1
                lefTail[trainTail[i].t] = i
            }
            if (trainHead[i].h != trainHead[i - 1].h) {
                rigHead[trainHead[i - 1].h] = i - 1
                lefHead[trainHead[i].h] = i
            }
        }
        if (trainList.isNotEmpty()) {
            rigHead[trainHead.last().h] = trainList.size - 1
            rigTail[trainTail.last().t] = trainList.size - 1
        }
        leftMean = DoubleArray(relationNum)
        rightMean = DoubleArray(relationNum)
        for (i in 0 until entityNum) {
            if (lefHead[i] <= rigHead[i]) {
                for (j in lefHead[i] + 1..rigHead[i]) {
                    if (trainHead[j].r != trainHead[j - 1].r) {
                        leftMean[trainHead[j].r] += 1.0
                    }
                }
                leftMean[trainHead[lefHead[i]].r] += 1.0
            }
            if (lefTail[i] <= rigTail[i]) {
                for (j in lefTail[i] + 1..rigTail[i]) {
                    if (trainTail[j].r != trainTail[j - 1].r) {
                        rightMean[trainTail[j].r] += 1.0
                    }
                }
                rightMean[trainTail[lefTail[i]].r] += 1.0
            }
        }
        for (i in 0 until relationNum) {
            if (leftMean[i] != 0.0) {
                leftMean[i] = freqRel[i].toDouble() / leftMean[i]
            }
            if (rightMean[i] != 0.0) {
                rightMean[i] = freqRel[i].toDouble() / rightMean[i]
            }
        }
        logger.info { "relationNum=$relationNum" }
        logger.info { "entityNum=$entityNum" }
        return this
    }

    override fun run() {
        logger.info { "Start Initializing" }
        val timeElapsed =
            measureTimeMillis {
                relationVec = Array(relationNum) { DoubleArray(n) }
                entityVec = Array(entityNum) { DoubleArray(n) }
                runBlocking {
                    launch(Dispatchers.Default) {
                        relationVec.forEach {
                            for (ii in 0 until n) {
                                it[ii] = randn(0.0, 1.0 / n, -6.0 / Math.sqrt(n.toDouble()), 6.0 / Math.sqrt(n.toDouble()))
                            }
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
        logger.info { "End Initializing (${timeElapsed}ms)" }
        bfgs()
    }

    private fun bfgs() {
        logger.info { "Start BFGS" }
        res = 0.0
        val batchsize = trainList.size / nbatches
        val threadCount = threads.coerceAtLeast(1)
        val stepsPerThread = batchsize / threadCount
        logger.info { "batchsize: $batchsize" }
        for (epoch in 0 until nepoch) {
            res = 0.0
            for (batch in 0 until nbatches) {
                runBlocking {
                    repeat(threadCount) {
                        launch(Dispatchers.Default) {
                            for (k in stepsPerThread downTo 0) {
                                val i = randMax(trainList.size)
                                var j = randMax(entityNum)
                                var pr = 500.0
                                if (method != 0) {
                                    pr = 1000.0 * rightMean[trainList[i].r] /
                                        (rightMean[trainList[i].r] + leftMean[trainList[i].r])
                                }
                                if (randMax(1000) < pr) {
                                    j = corruptHead(trainList[i].h, trainList[i].r)
                                    trainKb(trainList[i].h, trainList[i].t, trainList[i].r, trainList[i].h, j, trainList[i].r)
                                } else {
                                    j = corruptTail(trainList[i].t, trainList[i].r)
                                    trainKb(trainList[i].h, trainList[i].t, trainList[i].r, j, trainList[i].t, trainList[i].r)
                                }
                                norm(relationVec[trainList[i].r])
                                norm(entityVec[trainList[i].h])
                                norm(entityVec[trainList[i].t])
                                norm(entityVec[j])
                            }
                        }
                    }
                }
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
        val e2Vec = entityVec[e2]
        val e1Vec = entityVec[e1]
        val relVec = relationVec[rel]
        for (ii in 0 until n) {
            sum += Math.abs(e2Vec[ii] - e1Vec[ii] - relVec[ii])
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
        val e2AVec = entityVec[e2A]
        val e1AVec = entityVec[e1A]
        val relAVec = relationVec[relA]
        val e2BVec = entityVec[e2B]
        val e1BVec = entityVec[e1B]
        val relBVec = relationVec[relB]

        for (ii in 0 until n) {
            var x = e2AVec[ii] - e1AVec[ii] - relAVec[ii]
            x = if (x > 0) -rate else rate
            relAVec[ii] -= x
            e1AVec[ii] -= x
            e2AVec[ii] += x
            x = e2BVec[ii] - e1BVec[ii] - relBVec[ii]
            x = if (x > 0) rate else -rate
            relBVec[ii] -= x
            e1BVec[ii] -= x
            e2BVec[ii] += x
        }
    }

    private fun l1Distance(
        a: DoubleArray,
        b: DoubleArray,
    ): Double {
        var sum = 0.0
        for (i in a.indices) {
            sum += kotlin.math.abs(a[i] - b[i])
        }
        return sum
    }

    private fun corruptHead(h: Int, r: Int): Int {
        var lef = lefHead[h] - 1
        var rig = rigHead[h]
        while (lef + 1 < rig) {
            val mid = (lef + rig) shr 1
            if (trainHead[mid].r >= r) {
                rig = mid
            } else {
                lef = mid
            }
        }
        val ll = rig
        lef = lefHead[h]
        rig = rigHead[h] + 1
        while (lef + 1 < rig) {
            val mid = (lef + rig) shr 1
            if (trainHead[mid].r <= r) {
                lef = mid
            } else {
                rig = mid
            }
        }
        val rr = lef
        val tmp = randMax(entityNum - (rr - ll + 1))
        if (tmp < trainHead[ll].t) {
            return tmp
        }
        if (tmp > trainHead[rr].t - rr + ll - 1) {
            return tmp + rr - ll + 1
        }
        lef = ll
        rig = rr + 1
        while (lef + 1 < rig) {
            val mid = (lef + rig) shr 1
            if (trainHead[mid].t - mid + ll - 1 < tmp) {
                lef = mid
            } else {
                rig = mid
            }
        }
        return tmp + lef - ll + 1
    }

    private fun corruptTail(t: Int, r: Int): Int {
        var lef = lefTail[t] - 1
        var rig = rigTail[t]
        while (lef + 1 < rig) {
            val mid = (lef + rig) shr 1
            if (trainTail[mid].r >= r) {
                rig = mid
            } else {
                lef = mid
            }
        }
        val ll = rig
        lef = lefTail[t]
        rig = rigTail[t] + 1
        while (lef + 1 < rig) {
            val mid = (lef + rig) shr 1
            if (trainTail[mid].r <= r) {
                lef = mid
            } else {
                rig = mid
            }
        }
        val rr = lef
        val tmp = randMax(entityNum - (rr - ll + 1))
        if (tmp < trainTail[ll].h) {
            return tmp
        }
        if (tmp > trainTail[rr].h - rr + ll - 1) {
            return tmp + rr - ll + 1
        }
        lef = ll
        rig = rr + 1
        while (lef + 1 < rig) {
            val mid = (lef + rig) shr 1
            if (trainTail[mid].h - mid + ll - 1 < tmp) {
                lef = mid
            } else {
                rig = mid
            }
        }
        return tmp + lef - ll + 1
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
