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
class TransDx : EmbeddingEx {

    private val logger = KotlinLogging.logger {}

    private val leftEntity: MutableMap<Int, MutableMap<Int, MutableList<Int>>> = mutableMapOf()
    private val rightEntity: MutableMap<Int, MutableMap<Int, MutableList<Int>>> = mutableMapOf()
    private var relationTmp: Array<DoubleArray> = arrayOf()
    private var entityTmp: Array<DoubleArray> = arrayOf()
    private var relationTransTmp: Array<DoubleArray> = arrayOf()
    private var entityTransTmp: Array<DoubleArray> = arrayOf()
    private var leftMean: MutableMap<Int, Double> = mutableMapOf()
    private var rightMean: MutableMap<Int, Double> = mutableMapOf()
    private var leftVar: MutableMap<Int, Double> = mutableMapOf()
    private var rightVar: MutableMap<Int, Double> = mutableMapOf()
    private var entityTransVec: Array<DoubleArray> = arrayOf()
    private var relationTransVec: Array<DoubleArray> = arrayOf()

    /**
     * Dimension of Relation (Dimension of Entity is n)
     */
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
        val relationId = relation2id[relation]!!
        val relTransVec = relationTransVec[relationId]
        val tailVec = entityVec[entity2id[head]!!]
        val tailTransVec = entityTransVec[entity2id[head]!!]
        var tmp2  = DoubleArray(m)
        var ee2 = 0.0
        for (ii in 0 until n) {
            ee2 += tailTransVec[ii] * tailVec[ii]
        }
        for (ii in 0 until m) {
            tmp2[ii] = ee2 * relTransVec[ii]
            if (ii < n) {
                tmp2[ii] += tailVec[ii]
            }
        }
        val vecC = arrayAdd(tmp2, relationVec[relation2id[relation]!!])

        //    val r = a*vecA + vecR1
        val map: MutableMap<String, Double> = mutableMapOf()
        runBlocking {
            entityVec.forEachIndexed { index, value ->
                launch(Dispatchers.Default) {
                    val tmp1 = DoubleArray(m)
                    var ee1 = 0.0
                    val headVecIndex = value
                    val headTransVecIndex = entityTransVec[index]
                    for (ii in 0 until n) {
                        ee1 += headTransVecIndex[ii] * headVecIndex[ii]
                    }
                    for (ii in 0 until m) {
                        tmp1[ii] = ee1 * relTransVec[ii]
                        if (ii < n) {
                            tmp1[ii] += headVecIndex[ii]
                        }
                    }
                    val predict = euc.d(vecC, tmp1)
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
        val headTransVec = entityTransVec[entity2id[head]!!]
        val tailTransVec = entityTransVec[entity2id[tail]!!]
        var ee1 = 0.0
        var ee2 = 0.0
        for (ii in 0 until n) {
            ee1 += headTransVec[ii] * headVec[ii]
            ee2 += tailTransVec[ii] * tailVec[ii]
        }

        // R = T - H
        val map: MutableMap<String, Double> = mutableMapOf()
        runBlocking {
            relationVec.forEachIndexed { index, value ->
                launch(Dispatchers.Default) {
                    val relVec = value
                    val relTransVec = relationTransVec[index]
                    var tmp1  = DoubleArray(m)
                    var tmp2  = DoubleArray(m)
                    for (ii in 0 until m) {
                        tmp1[ii] = ee1 * relTransVec[ii]
                        tmp2[ii] = ee2 * relTransVec[ii]
                        if (ii < n) {
                            tmp1[ii] += headVec[ii]
                            tmp2[ii] += tailVec[ii]
                        }
                    }
                    val predict = euc.d(arraySub(tmp2, tmp2), relVec)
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
        val relationId = relation2id[relation]!!
        val relTransVec = relationTransVec[relationId]
        val tailVec = entityVec[entity2id[tail]!!]
        val tailTransVec = entityTransVec[entity2id[tail]!!]
        var tmp2  = DoubleArray(m)
        var ee2 = 0.0
        for (ii in 0 until n) {
            ee2 += tailTransVec[ii] * tailVec[ii]
        }
        for (ii in 0 until m) {
            tmp2[ii] = ee2 * relTransVec[ii]
            if (ii < n) {
                tmp2[ii] += tailVec[ii]
            }
        }
        val vecC = arraySub(tmp2, relationVec[relation2id[relation]!!])

        //    H = a*T - R
        val map: MutableMap<String, Double> = mutableMapOf()
        runBlocking {
            entityVec.forEachIndexed { index, value ->
                launch(Dispatchers.Default) {
                    val tmp1 = DoubleArray(m)
                    var ee1 = 0.0
                    val headVecIndex = value
                    val headTransVecIndex = entityTransVec[index]
                    for (ii in 0 until n) {
                        ee1 += headTransVecIndex[ii] * headVecIndex[ii]
                    }
                    for (ii in 0 until m) {
                        tmp1[ii] = ee1 * relTransVec[ii]
                        if (ii < n) {
                            tmp1[ii] += headVecIndex[ii]
                        }
                    }
                    val predict = euc.d(vecC, tmp1)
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
        val relationId = relation2id[relation]!!
        val relTransVec = relationTransVec[relationId]
        val headVec = entityVec[entity2id[head]!!]
        val tailVec = entityVec[entity2id[tail]!!]
        val headTransVec = entityTransVec[entity2id[head]!!]
        val tailTransVec = entityTransVec[entity2id[tail]!!]
        var tmp1  = DoubleArray(m)
        var tmp2  = DoubleArray(m)
        var ee1 = 0.0
        var ee2 = 0.0
        for (ii in 0 until n) {
            ee1 += headTransVec[ii] * headVec[ii]
            ee2 += tailTransVec[ii] * tailVec[ii]
        }
        for (ii in 0 until m) {
            tmp1[ii] = ee1 * relTransVec[ii]
            tmp2[ii] = ee2 * relTransVec[ii]
            if (ii < n) {
                tmp1[ii] += headVec[ii]
                tmp2[ii] += tailVec[ii]
            }
         }
        return (euc.d(tmp2, arrayAdd(tmp1, relationVec[relation2id[relation]!!])) < score)
    }

    override fun getHeadDistance(head: Int, relation: Int, tail: Int): Double {
        val tailVec = entityVec[tail]
        val headVec = entityVec[head]
        val relTransVec = relationTransVec[relation]
        val headTransVec = entityTransVec[head]
        val tailTransVec = entityTransVec[tail]
        var tmp1  = DoubleArray(m)
        var tmp2  = DoubleArray(m)
        var ee1 = 0.0
        var ee2 = 0.0
        for (ii in 0 until n) {
            ee1 += headTransVec[ii] * headVec[ii]
            ee2 += tailTransVec[ii] * tailVec[ii]
        }
        for (ii in 0 until m) {
            tmp1[ii] = ee1 * relTransVec[ii]
            tmp2[ii] = ee2 * relTransVec[ii]
            if (ii < n) {
                tmp1[ii] += headVec[ii]
                tmp2[ii] += tailVec[ii]
            }
        }
        val vecCC = arraySub(tmp2, relationVec[relation])
        return euc.d(vecCC, tmp1)
    }

    override fun prepare(entities: List<String>, relations: List<String>, triples: List<Triple<String, String, String>>): TransDx {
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

    private fun calcSum(e1: Int, e2: Int, rel: Int, tmp1: DoubleArray, tmp2: DoubleArray): Triple<Double, Double, Double> {
        var sum = 0.0
        var ee1 = 0.0
        var ee2 = 0.0
        for (ii in 0 until n) {
            ee1 += entityTransVec[e1][ii] * entityVec[e1][ii]
            ee2 += entityTransVec[e2][ii] * entityVec[e2][ii]
        }
        for (ii in 0 until m) {
            tmp1[ii] = ee1 * relationTransVec[rel][ii]
            tmp2[ii] = ee2 * relationTransVec[rel][ii]
            if (ii < n) {
                tmp1[ii] += entityVec[e1][ii]
                tmp2[ii] += entityVec[e2][ii]
            }
            sum += Math.abs(tmp1[ii] + relationVec[rel][ii] - tmp2[ii])
        }
        return Triple(sum, ee1, ee2)
    }

    private fun norm(con: DoubleArray, dimension: Int) {
        var x = 0.0
        for (ii in 0 until dimension)
            x += con[ii] * con[ii]
        x = Math.sqrt(x)
        if (x > 1)
            for (ii in 0 until dimension)
                con[ii] /= x
    }

    private fun norm(con: DoubleArray, conTrans: DoubleArray, relTrans: DoubleArray) {
        var x = 0.0
        var ee = 0.0
        var tmp1 = 0.0
        for (i in 0 until n)
            ee += con[i] * conTrans[i]
        for (i in 0 until m) {
            var tmp = ee * relTrans[i]
            if (i < n)
                tmp = tmp + con[i]
            x += tmp * tmp
            tmp1 += tmp * 2 * relTrans[i]
        }
        if (x > 1) {
            var lambda = 1.0
            for (i in 0 until m) {
                var tmp = ee * relTrans[i]
                if (i < n)
                    tmp = tmp + con[i]
                tmp = tmp + tmp
                relTrans[i] -= rate * lambda * tmp * ee
                if (i < n)
                    con[i] -= rate * lambda * tmp
            }
            for (i in 0 until n) {
                con[i] -= rate * lambda * tmp1 * conTrans[i]
                conTrans[i] -= rate * lambda * tmp1 * con[i]
            }
        }
    }

    fun norm(h: Int, t: Int, r: Int, j: Int) {
        norm(relationTmp[r], m)
        norm(entityTmp[h], n)
        norm(entityTmp[t], n)
        norm(entityTmp[j], n)
        norm(entityTmp[h], entityTransTmp[h], relationTransTmp[r])
        norm(entityTmp[t], entityTransTmp[t], relationTransTmp[r])
        norm(entityTmp[j], entityTransTmp[j], relationTransTmp[r])
    }

    override fun run() {
        relationVec = Array(relationNum) { DoubleArray(m) }
        entityVec = Array(entityNum) { DoubleArray(n) }
        relationTransVec = Array(relationNum) { DoubleArray(m) }
        entityTransVec = Array(entityNum) { DoubleArray(n) }
        runBlocking {
            launch(Dispatchers.Default) {
                for (j in 0 until relationNum) {
                    val rV = relationVec[j]
                    val rtV = relationTransVec[j]
                    for (ii in 0 until m) {
                        rV[ii] = randn(0.0, 1.0 / m.toDouble(), -1.0, 1.0)
                        rtV[ii] = randn(0.0, 1.0 / m.toDouble(), -1.0, 1.0)
                    }
                    norm(rtV, m)
                }
            }
            for (i in 0 until (entityNum / initbatch) + 1) {
                launch(Dispatchers.Default) {
                    for (j in i * initbatch until (i + 1) * initbatch - 1) {
                        if (j >= entityNum) break
                        val eV = entityVec[j]
                        val etV = entityVec[j]
                        for (ii in 0 until n) {
                            eV[ii] = randn(0.0, 1.0 / n, -6.0 / Math.sqrt(n.toDouble()), 6.0 / Math.sqrt(n.toDouble()))
                            etV[ii] = randn(0.0, 1.0 / n, -6.0 / Math.sqrt(n.toDouble()), 6.0 / Math.sqrt(n.toDouble()))
                        }
                        norm(eV, n)
                        norm(etV, n)
                    }
                }
            }
        }
        bfgs()
    }

    private fun bfgs() {
        res = 0.0
        val sizeOfTriple = trainData.size
        val trainList = trainData.toList()
        val batchSize = sizeOfTriple / nbatches +1
        logger.info("batchsize : $batchSize")
//        relationTmp = relationVec.clone()
//        entityTmp = entityVec.clone()
//        relationTransTmp = relationTransVec.clone()
//        entityTransTmp = entityTransVec.clone()
        relationTmp = relationVec
        entityTmp = entityVec
        relationTransTmp = relationTransVec
        entityTransTmp = entityTransVec
        for (epoch in 0 until nepoch) {
            res = 0.0
            for (batch in 0 until nbatches) {
                runBlocking {
                    launch(Dispatchers.Default) {
                        var tmpValue: Array<DoubleArray> = Array(4) { DoubleArray(m) }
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
                                    trainKb(target.first.first, target.first.third, target.first.second, target.first.first, j, target.first.second, tmpValue)
                                } else {
                                    while (ok.contains(Triple(j, target.first.second, target.first.third)) || j == target.first.third) {
                                        j = randMax(entityNum)
                                    }
                                    logger.debug("Learn O1 : $j")
                                    trainKb(target.first.first, target.first.third, target.first.second, j, target.first.third, target.first.second, tmpValue)
                                }
                                norm(target.first.first, target.first.third, target.first.second, j)
                            } else {
                                logger.debug("Learn TF : $i (${target.second})")
                                trainKb(target.first.first, target.first.third, target.first.second, target.second)
                                norm(relationTmp[target.first.second], m)
                                norm(entityTmp[target.first.first], n)
                                norm(entityTmp[target.first.third], n)
                                norm(entityTmp[target.first.first], entityTransTmp[target.first.first], relationTransTmp[target.first.second])
                                norm(entityTmp[target.first.third], entityTransTmp[target.first.third], relationTransTmp[target.first.second])
                            }
                        }
                    }
                }
//                relationVec = relationTmp.clone()
//                entityVec = entityTmp.clone()
//                relationTransVec = relationTransTmp.clone()
//                entityTransVec = entityTransTmp.clone()
            }
            logger.info("epoch:$epoch $res")
        }
    }

    private fun gradient(e1A: Int, e2A: Int, relA: Int, belta: Int, same: Int, tmp1: DoubleArray, tmp2: DoubleArray, e1: Double, e2: Double) {
        var x = 0.0
        var s = 0.0
        for (ii in 0 until m) {
            x = tmp2[ii] - tmp1[ii] - relationVec[relA][ii]
            if (x > 0) x = belta * rate else x = -belta * rate
            s += x * relationTransVec[relA][ii]
            relationTransTmp[relA][ii] -= same * x * e1
            relationTransTmp[relA][ii] += same * x * e2
            relationTmp[relA][ii] -= same * x
            if (ii < n) {
                entityTmp[e1A][ii] -= same * x
                entityTmp[e2A][ii] += same * x
            }
        }
        s = s * same
        for (ii in 0 until n) {
            entityTmp[e1A][ii] -= s * entityTransVec[e1A][ii]
            entityTransTmp[e1A][ii] -= s * entityVec[e1A][ii]
            entityTmp[e2A][ii] += s * entityTransVec[e2A][ii]
            entityTransTmp[e2A][ii] += s * entityVec[e2A][ii]
        }
    }

    private fun trainKb(e1_a: Int, e2_a: Int, rel_a: Int, e1_b: Int, e2_b: Int, rel_b: Int, tmp: Array<DoubleArray>) {
        val sum1 = calcSum(e1_a, e2_a, rel_a, tmp[0], tmp[1])
        val sum2 = calcSum(e1_b, e2_b, rel_b, tmp[2], tmp[3])
        if (sum1.first + margin > sum2.first) {
            res += margin + sum1.first - sum2.first
            gradient(e1_a, e2_a, rel_a, -1, 1, tmp[0], tmp[1], sum1.second, sum1.third)
            gradient(e1_b, e2_b, rel_b, 1, 1, tmp[2], tmp[3], sum2.second, sum2.third)
        }

    }

    private fun trainKb(e1A: Int, e2A: Int, relA: Int, flag: Int) {
        val tmp1 = DoubleArray(m)
        val tmp2 = DoubleArray(m)

        val sum1 = calcSum(e1A, e2A, relA, tmp1, tmp2)
        if (flag == 1 && sum1.first > 0.05) {
            gradient(e1A, e2A, relA, -1, 1, tmp1, tmp2, sum1.second, sum1.third)
            res = res + sum1.first
        } else if (flag == 0 && sum1.first < margin) {
            gradient(e1A, e2A, relA, 1, 1, tmp1, tmp2, sum1.second, sum1.third)
            res = res + (margin - sum1.first)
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
        oos.writeObject(entityTransVec)
        oos.writeObject(relationTransVec)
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
            is Array<*> -> entityTransVec = x as Array<DoubleArray>
        }
        x = oos.readObject()
        when (x) {
            is Array<*> -> relationTransVec = x as Array<DoubleArray>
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
