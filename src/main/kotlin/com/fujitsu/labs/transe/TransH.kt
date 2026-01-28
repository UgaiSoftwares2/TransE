package com.fujitsu.labs.transe

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import mu.KotlinLogging
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.ObjectInputStream
import java.io.ObjectOutputStream

/**
 * TransRを用いた学習、予測を行うクラス.
 * @author ugai@fujitsu.com
 */
class TransH : Embedding {
    private val logger = KotlinLogging.logger {}

    private val leftEntity: MutableMap<Int, MutableMap<Int, MutableList<Int>>> = mutableMapOf()
    private val rightEntity: MutableMap<Int, MutableMap<Int, MutableList<Int>>> = mutableMapOf()
    private var relationTmp: Array<DoubleArray> = arrayOf()
    private var entityTmp: Array<DoubleArray> = arrayOf()
    private var leftMean: MutableMap<Int, Double> = mutableMapOf()
    private var rightMean: MutableMap<Int, Double> = mutableMapOf()
    private var leftVar: MutableMap<Int, Double> = mutableMapOf()
    private var rightVar: MutableMap<Int, Double> = mutableMapOf()
    private var a: Array<DoubleArray> = arrayOf()
    private var aTmp: Array<DoubleArray> = arrayOf()

    constructor(fileName: String) : super(fileName)

    constructor() : super()

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     */
    override fun predictTail0(
        head: String,
        relation: String,
    ): Map<String, Double> {
        val e1Vec = DoubleArray(n)
        val relationId = relation2id[relation]!!
        val aRelationId = a[relationId]
        val headVec = entityVec[entity2id[head]!!]
        var tmp1 = 0.0
        for (jj in 0 until n) {
            tmp1 += aRelationId[jj] * headVec[jj]
        }
        for (ii in 0 until n) {
            e1Vec[ii] += headVec[ii] - tmp1 * aRelationId[ii]
        }
        val vecC = arrayAdd(e1Vec, relationVec[relationId])

        //    val r = a*vecA + vecR1
        val map: MutableMap<String, Double> = mutableMapOf()
        runBlocking {
            entityVec.forEachIndexed { index, value ->
                launch(Dispatchers.Default) {
                    val e2Vec = DoubleArray(n)
                    val entityVecIndex = value
                    var tmp2 = 0.0
                    for (jj in 0 until n) {
                        tmp2 += aRelationId[jj] * entityVecIndex[jj]
                    }
                    for (jj in 0 until n) {
                        e2Vec[jj] += entityVecIndex[jj] - tmp2 * aRelationId[jj]
                    }
                    val predict = euc.d(vecC, e2Vec)
                    synchronized(map) {
                        map[id2entity[index]!!] = predict
                    }
                }
            }
        }
        map.remove(head)
        map.remove(relation)
        return map
            .toList()
            .sortedBy { it.second }
            .associate { it.first to it.second }
            .toMap()
    }

    /**
     * ヘッドとテールからリレーションを予測するメソッド.
     */
    override fun predictRelation0(
        head: String,
        tail: String,
    ): Map<String, Double> {
        val headVec = entityVec[entity2id[head]!!]
        val tailVec = entityVec[entity2id[tail]!!]

        // R = T - H
        val map: MutableMap<String, Double> = mutableMapOf()
        runBlocking {
            relationVec.forEachIndexed { index, value ->
                launch(Dispatchers.Default) {
                    val e1Vec = DoubleArray(n)
                    val e2Vec = DoubleArray(n)
                    val relationVecIndex = value
                    val aRelationId = a[index]
                    var tmp1 = 0.0
                    var tmp2 = 0.0
                    for (jj in 0 until n) {
                        tmp1 += aRelationId[jj] * headVec[jj]
                        tmp2 += aRelationId[jj] * tailVec[jj]
                    }
                    for (ii in 0 until n) {
                        e1Vec[ii] += headVec[ii] - tmp1 * aRelationId[ii]
                        e2Vec[ii] += tailVec[ii] - tmp2 * aRelationId[ii]
                    }
                    val predict = euc.d(arraySub(e2Vec, e1Vec), relationVecIndex)
                    synchronized(map) {
                        map[id2relation[index]!!] = predict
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
        val e1Vec = DoubleArray(n)
        val relationId = relation2id[relation]!!
        val aRelationId = a[relationId]
        val headVec = entityVec[entity2id[tail]!!]
        var tmp1 = 0.0
        for (jj in 0 until n) {
            tmp1 += aRelationId[jj] * headVec[jj]
        }
        for (ii in 0 until n) {
            e1Vec[ii] += headVec[ii] - tmp1 * aRelationId[ii]
        }
        val vecC = arraySub(e1Vec, relationVec[relationId])

        //    H = a*T - R
        val map: MutableMap<String, Double> = mutableMapOf()
        runBlocking {
            entityVec.forEachIndexed { index, value ->
                launch(Dispatchers.Default) {
                    val e2Vec = DoubleArray(n)
                    val entityVecIndex = value
                    var tmp2 = 0.0
                    for (jj in 0 until n) {
                        tmp2 += aRelationId[jj] * entityVecIndex[jj]
                    }
                    for (jj in 0 until n) {
                        e2Vec[jj] += entityVecIndex[jj] - tmp2 * aRelationId[jj]
                    }
                    val predict = euc.d(vecC, e2Vec)
                    synchronized(map) {
                        map[id2entity[index]!!] = predict
                    }
                }
            }
        }
        map.remove(tail)
        map.remove(relation)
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
        val e1Vec = DoubleArray(n)
        val e2Vec = DoubleArray(n)
        val relationId = relation2id[relation]!!
        val aRelationId = a[relationId]
        val headVec = entityVec[entity2id[head]!!]
        val tailVec = entityVec[entity2id[tail]!!]
        var tmp1 = 0.0
        var tmp2 = 0.0
        for (jj in 0 until n) {
            tmp1 += aRelationId[jj] * headVec[jj]
            tmp2 += aRelationId[jj] * tailVec[jj]
        }
        for (ii in 0 until n) {
            e1Vec[ii] += headVec[ii] - tmp1 * aRelationId[ii]
            e2Vec[ii] += tailVec[ii] - tmp2 * aRelationId[ii]
        }
        return (euc.d(e2Vec, arrayAdd(e1Vec, relationVec[relation2id[relation]!!])) < score)
    }

    override fun prepare(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): TransH {
        this.entities = entities
        this.relations = relations
        entityNum = entities.size
        relationNum = relations.size
        runBlocking {
            launch(Dispatchers.Default) {
                for (i in 0 until entities.size) {
                    entity2id[entities[i]] = i
                    id2entity[i] = entities[i]
                }
            }
            launch(Dispatchers.Default) {
                for (i in 0 until relations.size) {
                    relation2id[relations[i]] = i
                    id2relation[i] = relations[i]
                }
            }
        }
        for (triple in triples) {
            if (!entity2num.containsKey(entity2id[triple.first])) {
                entity2num[entity2id[triple.first]!!] = 0
            }
            entity2num[entity2id[triple.first]!!] = entity2num[entity2id[triple.first]]!! + 1
            if (!entity2num.containsKey(entity2id[triple.second])) {
                entity2num[entity2id[triple.second]!!] = 0
            }
            entity2num[entity2id[triple.second]!!] = entity2num[entity2id[triple.second]]!! + 1
            if (!leftEntity.containsKey(relation2id[triple.third])) {
                leftEntity[relation2id[triple.third]!!] = mutableMapOf()
            }
            if (!leftEntity[relation2id[triple.third]]!!.containsKey(entity2id[triple.first])) {
                leftEntity[relation2id[triple.third]]!![entity2id[triple.first]!!] = mutableListOf()
            }
            leftEntity[relation2id[triple.third]!!]!![entity2id[triple.first]!!]!!.add(entity2id[triple.second]!!)
            if (!rightEntity.containsKey(relation2id[triple.third])) {
                rightEntity.put(relation2id[triple.third]!!, mutableMapOf())
            }
            if (!rightEntity[relation2id[triple.third]]!!.containsKey(entity2id[triple.second])) {
                rightEntity[relation2id[triple.third]]!![entity2id[triple.second]!!] = mutableListOf()
            }
            rightEntity[relation2id[triple.third]!!]!![entity2id[triple.second]!!]!!.add(entity2id[triple.first]!!)
            add(entity2id[triple.first]!!, entity2id[triple.second]!!, relation2id[triple.third]!!)
        }
        runBlocking {
            launch(Dispatchers.Default) {
                for (i in 0 until relationNum) {
                    var sum1 = 0.0
                    var sum2 = 0.0
                    var sum3 = 0.0
                    leftEntity[i]!!.forEach {
                        sum1 += 1.0
                        sum2 += it.value.size.toDouble()
                        sum3 += sqr(it.value.size.toDouble())
                    }
                    leftMean[i] = sum2 / sum1
                    leftVar[i] = sum3 / sum1 - sqr(leftMean[i]!!)
                }
            }
            launch(Dispatchers.Default) {
                for (i in 0 until relationNum) {
                    var sum1 = 0.0
                    var sum2 = 0.0
                    var sum3 = 0.0
                    rightEntity[i]!!.forEach {
                        sum1 += 1.0
                        sum2 += it.value.size.toDouble()
                        sum3 += sqr(it.value.size.toDouble())
                    }
                    rightMean[i] = sum2 / sum1
                    rightVar[i] = sum3 / sum1 - sqr(rightMean[i]!!)
                }
            }
        }
        logger.info("relationNum=$relationNum")
        logger.info("entityNum=$entityNum")
        return this
    }

    private fun calcSum(
        e1: Int,
        e2: Int,
        rel: Int,
    ): Double {
        var tmp1 = 0.0
        var tmp2 = 0.0
        for (jj in 0 until n) {
            tmp1 += a[rel][jj] * entityVec[e1][jj]
            tmp2 += a[rel][jj] * entityVec[e2][jj]
        }
        var sum = 0.0
        for (ii in 0 until n) {
            sum +=
                Math.abs(entityVec[e2][ii] - tmp2 * a[rel][ii] - (entityVec[e1][ii] - tmp1 * a[rel][ii]) - relationVec[rel][ii])
        }
        return sum
    }

    private fun norm2one(a: DoubleArray) {
        val x = vecLen(a)
        for (ii in a.indices) {
            a[ii] /= x
        }
    }

    override fun run() {
        relationVec = Array(relationNum) { DoubleArray(n) }
        entityVec = Array(entityNum) { DoubleArray(n) }
        a = Array(relationNum) { DoubleArray(n) }
        runBlocking {
            launch(Dispatchers.Default) {
                a.forEach {
                    for (j in 0 until n) it[j] = randn(0.0, 1.0 / n, -1.0, 1.0)
                    norm2one(it)
                }
            }
            launch(Dispatchers.Default) {
                relationVec.forEach {
                    for (ii in 0 until n) {
                        it[ii] = randn(0.0, 1.0 / n.toDouble(), -1.0, 1.0)
                    }
                }
            }
            for (i in 0 until (entityNum / initbatch) + 1) {
                launch(Dispatchers.Default) {
                    for (j in i * initbatch until (i + 1) * initbatch - 1) {
                        if (j >= entityNum) break
                        val eV = entityVec[j]
                        for (ii in 0 until n) {
                            eV[ii] = randn(0.0, 1.0 / n, -6.0 / Math.sqrt(n.toDouble()), 6.0 / Math.sqrt(n.toDouble()))
                        }
                    }
                }
            }
        }
        bfgs()
    }

    private fun bfgs() {
        res = 0.0
        val batchSize = fbH.size / nbatches + 1
        logger.info("batchsize : $batchSize")
        relationTmp = relationVec.clone()
        entityTmp = entityVec.clone()
        aTmp = a.clone()
        for (epoch in 0 until nepoch) {
            res = 0.0
            runBlocking {
                for (batch in 0 until nbatches) {
                    launch(Dispatchers.Default) {
                        for (k in 0 until batchSize) {
                            val i = randMax(fbH.size)
                            var j = randMax(entityNum)
                            var pr = 1000 * rightMean[fbR[i]]!! / (rightMean[fbR[i]]!! + leftMean[fbR[i]]!!)
                            if (method == 0) {
                                pr = 500.0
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
                            norm(entityTmp[fbH[i]], aTmp[fbR[i]])
                            norm(entityTmp[fbL[i]], aTmp[fbR[i]])
                            norm(entityTmp[j], aTmp[fbR[i]])
                        }
                        relationVec = relationTmp.clone()
                        entityVec = entityTmp.clone()
                        a = aTmp.clone()
                    }
                }
            }
            logger.info("epoch:$epoch $res")
        }
    }

    private fun gradient(
        e1A: Int,
        e2A: Int,
        relA: Int,
        e1B: Int,
        e2B: Int,
        relB: Int,
    ) {
        gradientOne(e1A, e2A, relA, -1)
        gradientOne(e1B, e2B, relB, 1)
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

    private fun gradientOne(
        e1: Int,
        e2: Int,
        rel: Int,
        belta: Int,
    ) {
        var tmp1 = 0.0
        var tmp2 = 0.0
        var sumX = 0.0
        for (jj in 0 until n) {
            tmp1 += a[rel][jj] * entityVec[e1][jj]
            tmp2 += a[rel][jj] * entityVec[e2][jj]
        }
        for (ii in 0 until n) {
            var x = 2.0 * (entityVec[e2][ii] - tmp2 * a[rel][ii] - (entityVec[e1][ii] - tmp1 * a[rel][ii]) - relationVec[rel][ii])
            // for L1 distance function
            x = if (x > 0) 1.0 else -1.0
            sumX += x * a[rel][ii]
            relationTmp[rel][ii] -= belta * rate * x
            entityTmp[e1][ii] -= belta * rate * x
            entityTmp[e2][ii] += belta * rate * x
            aTmp[rel][ii] += belta * rate * x * tmp1
            aTmp[rel][ii] -= belta * rate * x * tmp2
        }
        for (ii in 0 until n) {
            aTmp[rel][ii] += belta * rate * sumX * entityVec[e1][ii]
            aTmp[rel][ii] -= belta * rate * sumX * entityVec[e2][ii]
        }

        norm(relationTmp[rel])
        norm(entityTmp[e1])
        norm(entityTmp[e2])

        norm2one(aTmp[rel])
        norm(relationTmp[rel], aTmp[rel])
    }

    private fun norm(
        a: DoubleArray,
        aa: DoubleArray,
    ) {
        norm2one(aa)
        var sum = 0.0
        while (true) {
            for (i in 0 until n) {
                sum += sqr(aa[i])
            }
            sum = Math.sqrt(sum)
            for (i in 0 until n) aa[i] /= sum
            var x = 0.0
            for (ii in 0 until n) {
                x += aa[ii] * a[ii]
            }
            if (x > 0.1) {
                for (ii in 0 until n) {
                    a[ii] -= rate * aa[ii]
                    aa[ii] -= rate * a[ii]
                }
            } else {
                break
            }
        }
        norm2one(aa)
    }

    private fun sqr(x: Double): Double = x * x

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
        oos.writeObject(a)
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
        x = oos.readObject()
        when (x) {
            is Array<*> -> a = x as Array<DoubleArray>
        }
        oos.close()
    }
}
