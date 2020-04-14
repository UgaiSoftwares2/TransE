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
class TransRx : EmbeddingEx {

    private val logger = KotlinLogging.logger {}

    private val leftEntity: MutableMap<Int, MutableMap<Int, MutableList<Int>>> = mutableMapOf()
    private val rightEntity: MutableMap<Int, MutableMap<Int, MutableList<Int>>> = mutableMapOf()
    private var relationTmp: Array<DoubleArray> = arrayOf()
    private var entityTmp: Array<DoubleArray> = arrayOf()
    private var leftMean: MutableMap<Int, Double> = mutableMapOf()
    private var rightMean: MutableMap<Int, Double> = mutableMapOf()
    private var leftVar: MutableMap<Int, Double> = mutableMapOf()
    private var rightVar: MutableMap<Int, Double> = mutableMapOf()
    private var a: Array<Array<DoubleArray>> = arrayOf()
    private var aTmp: Array<Array<DoubleArray>> = arrayOf()
    private var m: Int = 0

    constructor(fileName: String) : super(fileName) {
        m = n
    }

    constructor() : super() {
        m = n
    }

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     */
    override fun predictTail0(head: String, relation: String): Map<String, Double> {
        val e1Vec = DoubleArray(m)
        val relationId = relation2id[relation]!!
        val aRelationId = a[relationId]
        val headVec = entityVec[entity2id[head]!!]
        for (ii in 0 until m) {
            for (jj in 0 until n) {
                e1Vec[ii] += aRelationId[jj][ii] * headVec[jj]
            }
        }
        val vecC = arrayAdd(e1Vec, relationVec[relationId])

        //    val r = a*vecA + vecR1
        val map: MutableMap<String, Double> = mutableMapOf()
        runBlocking {
            entityVec.forEachIndexed { index, value ->
                launch(Dispatchers.Default) {
                    val e2Vec = DoubleArray(m)
                    val entityVecIndex = value
                    for (ii in 0 until m) {
                        for (jj in 0 until n) {
                            e2Vec[ii] += aRelationId[jj][ii] * entityVecIndex[jj]
                        }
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
        return map.toList().sortedBy { it.second }.associate { it.first to it.second }.toMap()
    }

    /**
     * ヘッドとテールからリレーションを予測するメソッド.
     */
    override fun predictRelation0(head: String, tail: String): Map<String, Double> {
        val headVec = entityVec[entity2id[head]!!]
        val tailVec = entityVec[entity2id[tail]!!]

        // R = T - H
        val map: MutableMap<String, Double> = mutableMapOf()
        runBlocking {
            relationVec.forEachIndexed { index, value ->
                launch(Dispatchers.Default) {
                    val e1Vec = DoubleArray(m)
                    val e2Vec = DoubleArray(m)
                    val relationVecIndex = value
                    val aRelationId = a[index]
                    for (ii in 0 until m) {
                        for (jj in 0 until n) {
                            e1Vec[ii] += aRelationId[jj][ii] * headVec[jj]
                            e2Vec[ii] += aRelationId[jj][ii] * tailVec[jj]
                        }
                    }
                    val predict = euc.d(arraySub(e2Vec, e1Vec), relationVecIndex)
                    synchronized(map) {
                        map[id2relation[index]!!] = predict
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
        val e1Vec = DoubleArray(m)
        val relationId = relation2id[relation]!!
        val aRelationId = a[relationId]
        val headVec = entityVec[entity2id[tail]!!]
        for (ii in 0 until m) {
            for (jj in 0 until n) {
                e1Vec[ii] += aRelationId[jj][ii] * headVec[jj]
            }
        }
        val vecC = arraySub(e1Vec, relationVec[relationId])

        //    H = a*T - R
        val map: MutableMap<String, Double> = mutableMapOf()
        runBlocking {
            entityVec.forEachIndexed { index, value ->
                launch(Dispatchers.Default) {
                    val e2Vec = DoubleArray(m)
                    val entityVecIndex = value
                    for (ii in 0 until m) {
                        for (jj in 0 until n) {
                            e2Vec[ii] += aRelationId[jj][ii] * entityVecIndex[jj]
                        }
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
        return map.toList().sortedBy { it.second }.associate { it.first to it.second }.toMap()
    }

    /**
     * 3つ組がナレッジグラフに含まれていそうかどうか予測する
     */
    override fun classify(head: String, relation: String, tail: String, score: Double): Boolean {
        val e1Vec = DoubleArray(m)
        val e2Vec = DoubleArray(m)
        val relationId = relation2id[relation]!!
        val aRelationId = a[relationId]
        val headVec = entityVec[entity2id[head]!!]
        val tailVec = entityVec[entity2id[tail]!!]
        for (ii in 0 until m) {
            for (jj in 0 until n) {
                e1Vec[ii] += aRelationId[jj][ii] * headVec[jj]
                e2Vec[ii] += aRelationId[jj][ii] * tailVec[jj]
            }
        }
        return (euc.d(e2Vec, arrayAdd(e1Vec, relationVec[relation2id[relation]!!])) < score)
    }

    override fun getHeadDistance(head: Int, relation: Int, tail: Int): Double {
        val e1Vec = DoubleArray(m)
        val e2Vec = DoubleArray(m)
        val vecAA = relationVec[relation]
        val tailVec = entityVec[tail]
        val headVec = entityVec[head]
        val aRelationId = a[relation]
        for (ii in 0 until m) {
            for (jj in 0 until n) {
                e1Vec[ii] += aRelationId[jj][ii] * headVec[jj]
                e2Vec[ii] += aRelationId[jj][ii] * tailVec[jj]
            }
        }
        val vecCC = arraySub(e2Vec, vecAA)
        return euc.d(vecCC, e1Vec)
    }

    override fun prepare(entities: List<String>, relations: List<String>, triples: List<Triple<String, String, String>>): TransRx {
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
            if (!rightEntity.containsKey(relation2id[triple.third]))
                rightEntity.put(relation2id[triple.third]!!, mutableMapOf())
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

    private fun calcSum(e1: Int, e2: Int, rel: Int): Triple<Double, DoubleArray, DoubleArray> {
        val e1Vec = DoubleArray(m)
        val e2Vec = DoubleArray(m)
        val relA =a[rel]
        val e1eVec = entityVec[e1]
        val e2eVec = entityVec[e2]
        val relVec = relationVec[rel]
        for (ii in 0 until m) {
            for (jj in 0 until n) {
                e1Vec[ii] += relA[jj][ii] * e1eVec[jj]
                e2Vec[ii] += relA[jj][ii] * e2eVec[jj]
            }
        }
        var sum = 0.0
        if (l1Flag)
            for (ii in 0 until m)
                sum += Math.abs(e2Vec[ii] - e1Vec[ii] - relVec[ii])
        else
            for (ii in 0 until m)
                sum += sqr(e2Vec[ii] - e1Vec[ii] - relVec[ii])
        return Triple(sum, e1Vec, e2Vec)
    }

    override fun run() {
        relationVec = Array(relationNum) { DoubleArray(m) }
        entityVec = Array(entityNum) { DoubleArray(n) }
        a = Array(relationNum) { Array(n) { DoubleArray(m) } }
        runBlocking {
            launch(Dispatchers.Default) {
                a.forEach { matrix ->
                    matrix.forEachIndexed { jj, array ->
                        for (ii in 0 until m) {
                            if (ii == jj)
                                array[ii] = 1.0
                            else
                                array[ii] = 0.0
                        }
                    }
                }
            }
            launch(Dispatchers.Default) {
                relationVec.forEach {
                    for (ii in 0 until m)
                        it[ii] = randn(0.0, 1.0 / m.toDouble(), -1.0, 1.0)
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
                        norm(eV)
                    }
                }
            }
        }
        bfgs()
    }

    private fun bfgs() {
        res = 0.0
//        relationTmp = relationVec.clone()
//        entityTmp = entityVec.clone()
//        aTmp = a.clone()
        relationTmp = relationVec
        entityTmp = entityVec
        aTmp = a
        val sizeOfTriple = trainData.size
        val trainList = trainData.toList()
        val batchSize = sizeOfTriple / nbatches + 1
        logger.info("batchsize : $batchSize")
        for (epoch in 0 until nepoch) {
            res = 0.0
            runBlocking {
                for (batch in 0 until nbatches) {
                    launch(Dispatchers.Default) {
                        for (k in 0 until batchSize) {
                            var i = randMax(sizeOfTriple)
                            val target = trainList[i]
                            if (target.second == 2) {
                                var j = randMax(entityNum)
                                if (randMax(2) == 0) {
                                    while (ok.contains(Triple(target.first.first, target.first.second, j)) || j == target.first.first) {
                                        j = randMax(entityNum)
                                    }
                                    logger.debug("Learn O0 : $j")
                                    gradientOnePlus(target.first.first, target.first.third, target.first.second, 1)
                                    gradientOnePlus(target.first.first, j, target.first.second, 0)
                                } else {
                                    while (ok.contains(Triple(j, target.first.second, target.first.third)) || j == target.first.third) {
                                        j = randMax(entityNum)
                                    }
                                    logger.debug("Learn O1 : $j")
                                    gradientOnePlus(target.first.first, target.first.third, target.first.second, 1)
                                    gradientOnePlus(j, target.first.third, target.first.second, 0)
                                }
                                norm(relationTmp[target.first.second])
                                norm(entityTmp[target.first.first])
                                norm(entityTmp[target.first.third])
                                norm(entityTmp[j])
                                norm(entityTmp[target.first.first], aTmp[target.first.second])
                                norm(entityTmp[target.first.third], aTmp[target.first.second])
                                norm(entityTmp[j], aTmp[target.first.second])
                            } else {
                                logger.debug("Learn TF : $i (${target.second})")
                                gradientOnePlus(target.first.first, target.first.third, target.first.second, target.second)
                                norm(relationTmp[target.first.second])
                                norm(entityTmp[target.first.first])
                                norm(entityTmp[target.first.third])
                                norm(entityTmp[target.first.first], aTmp[target.first.second])
                                norm(entityTmp[target.first.third], aTmp[target.first.second])
                            }
                        }
                    }
                }
            }
//            relationVec = relationTmp.clone()
//            entityVec = entityTmp.clone()
//            a = aTmp.clone()
            logger.info("epoch:$epoch $res")
        }
    }

    private fun gradient(e1A: Int, e2A: Int, relA: Int, e1B: Int, e2B: Int, relB: Int) {
        gradientOne(e1A, e2A, relA, -1)
        gradientOne(e1B, e2B, relB, 1)
    }

    private fun gradientOnePlus(e1A: Int, e2A: Int, relA: Int, flag: Int) {
        val sum1 = calcSum(e1A, e2A, relA)
        if (flag == 1 && sum1.first > 0.05) {
            gradientOne(e1A, e2A, relA, -1, sum1.second, sum1.third)
            res = res + sum1.first
        } else if (flag == 0 && sum1.first < margin) {
            gradientOne(e1A, e2A, relA, 1, sum1.second, sum1.third)
            res = res + (margin - sum1.first)
        }
    }

    private fun gradientOne(e1: Int, e2: Int, rel: Int, belta: Int) {
        val e1Vec = entityVec[e1]
        val e2Vec = entityVec[e2]
        val relVec = relationVec[rel]
        val e1Tmp = entityTmp[e1]
        val e2Tmp = entityTmp[e2]
        val relTmp = relationTmp[rel]
        val relA = a[rel]
        val relATmp = aTmp[rel]
        for (ii in 0 until m) {
            var tmp1 = 0.0
            var tmp2 = 0.0
            for (jj in 0 until n) {
                tmp1 += relA[jj][ii] * e1Vec[jj]
                tmp2 += relA[jj][ii] * e2Vec[jj]
            }
            var x = 2 * (tmp2 - tmp1 - relVec[ii])
            if (l1Flag) x = if (x > 0) 1.0 else -1.0
            for (jj in 0 until n) {
                relATmp[jj][ii] -= belta * rate * x * (e1Vec[jj] - e2Vec[jj])
                e1Tmp[jj] -= belta * rate * x * relA[jj][ii]
                e2Tmp[jj] += belta * rate * x * relA[jj][ii]
            }
            relTmp[ii] -= belta * rate * x
        }
    }

    private fun gradientOne(e1: Int, e2: Int, rel: Int, belta: Int, tmp1Vec: DoubleArray, tmp2Vec: DoubleArray) {
        val e1Vec = entityVec[e1]
        val e2Vec = entityVec[e2]
        val relVec = relationVec[rel]
        val e1Tmp = entityTmp[e1]
        val e2Tmp = entityTmp[e2]
        val relTmp = relationTmp[rel]
        val relA = a[rel]
        val relATmp = aTmp[rel]
        for (ii in 0 until m) {
            var x = 2 * (tmp2Vec[ii] - tmp1Vec[ii] - relVec[ii])
            if (l1Flag) x = if (x > 0) 1.0 else -1.0
            for (jj in 0 until n) {
                relATmp[jj][ii] -= belta * rate * x * (e1Vec[jj] - e2Vec[jj])
                e1Tmp[jj] -= belta * rate * x * relA[jj][ii]
                e2Tmp[jj] += belta * rate * x * relA[jj][ii]
            }
            relTmp[ii] -= belta * rate * x
        }
    }

    private fun norm(a: DoubleArray, aa: Array<DoubleArray>) {
        val lambda = 1.0
        while (true) {
            var x = 0.0
            for (ii in 0 until m) {
                var tmp = 0.0
                for (jj in 0 until n)
                    tmp += aa[jj][ii] * a[jj]
                x += sqr(tmp)
            }
            if (x > 1) {
                for (ii in 0 until m) {
                    var tmp = 0.0
                    for (jj in 0 until n)
                        tmp += aa[jj][ii] * a[jj]
                    tmp *= 2.0
                    for (jj in 0 until n) {
                        aa[jj][ii] -= rate * lambda * tmp * a[jj]
                        a[jj] -= rate * lambda * tmp * aa[jj][ii]
                    }
                }
            } else
                break
        }
    }

    private fun sqr(x: Double): Double {
        return x * x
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
            is Array<*> -> a = x as Array<Array<DoubleArray>>
        }
        oos.close()
    }
}
