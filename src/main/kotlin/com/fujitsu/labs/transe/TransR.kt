package com.fujitsu.labs.transe

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import mu.KotlinLogging
import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.linalg.ops.transforms.Transforms
import java.io.EOFException
import java.io.IOException
import java.io.ObjectInputStream
import java.io.ObjectOutputStream

/**
 * TransRを用いた学習、予測を行うクラス.
 * @author ugai@fujitsu.com
 */
class TransR : Embedding {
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

    private var relationMatrixMap: Map<String, INDArray> = mapOf()

    private companion object {
        const val VECTOR_FORMAT = "TransR:1"
    }

    override fun writeModelData(output: ObjectOutputStream) {
        output.writeObject(VECTOR_FORMAT)
        output.writeObject(a)
    }

    @Suppress("UNCHECKED_CAST")
    override fun readModelData(
        input: ObjectInputStream,
        entities: Array<DoubleArray>,
        relations: Array<DoubleArray>,
    ) {
        val matrices =
            try {
                val format = input.readObject()
                if (format != VECTOR_FORMAT) {
                    throw IOException("Unsupported TransR vector format: $format")
                }
                input.readObject() as? Array<Array<DoubleArray?>?>
                    ?: throw IOException("Invalid TransR projection matrices")
            } catch (e: EOFException) {
                throw IOException("TransR projection matrices are missing. Retrain and save the model again.", e)
            }

        val entityDimension = entities.firstOrNull()?.size ?: n
        val relationDimension = relations.firstOrNull()?.size ?: m
        if (entities.any { it.size != entityDimension } ||
            relations.any { it.size != relationDimension } ||
            matrices.size != relations.size ||
            matrices.any { matrix ->
                matrix == null || matrix.size != entityDimension || matrix.any { it == null || it.size != relationDimension }
            }
        ) {
            throw IOException("TransR projection matrix dimensions do not match the saved vectors")
        }

        a = matrices as Array<Array<DoubleArray>>
        relationMatrixMap = emptyMap()
    }

    fun getRelationMatrixMap(): Map<String, INDArray> {
        if (relationMatrixMap.isEmpty()) {
            relationMatrixMap = id2relation.asIterable().associate { it.value to Nd4j.create(a[it.key]) }.toMap()
        }
        return relationMatrixMap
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
        val erMatrix = getRelationMatrixMap()

        val vecA = entityMap[head]!!
        val vecR1 = relationMap[relation]!!
        val rMatrix = erMatrix[relation]!!
        //    val r = a*vecA + vecR1
        var vecC = vecA.mmul(rMatrix).add(vecR1)
        val map: MutableMap<String, Double> = mutableMapOf()
        runBlocking {
            entityMap.forEach {
                launch(Dispatchers.Default) {
                    val predict = Transforms.euclideanDistance(vecC, entityMap[it.key]!!.mmul(rMatrix))
                    synchronized(map) {
                        map[it.key] = predict
                    }
                }
            }
        }
        return map.toList().sortedBy { it.second }.associate { it.first to it.second }.toMap()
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
        val erMatrix = getRelationMatrixMap()
        val vecA = entityMap[head]!!
        val vecR1 = entityMap[tail]!!
        //    val r = vecA + vecR1
        val vecC = vecR1.sub(vecA)
        val map: MutableMap<String, Double> = mutableMapOf()
        runBlocking {
            relationMap.forEach {
                launch(Dispatchers.Default) {
                    val predict = Transforms.euclideanDistance(vecC.mmul(erMatrix[it.key]), relationMap[it.key]!!)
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
        val erMatrix = getRelationMatrixMap()
        val vecA = relationMap[relation]!!
        val vecR1 = entityMap[tail]!!
        val rMatrix = erMatrix[relation]!!
        //    val r = vecA + vecR1
        val vecC = vecR1.mmul(rMatrix).sub(vecA)
        val map: MutableMap<String, Double> = mutableMapOf()
        runBlocking {
            entityMap.forEach {
                launch(Dispatchers.Default) {
                    val predict = Transforms.euclideanDistance(vecC, entityMap[it.key]!!.mmul(rMatrix))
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
        val relationMatrix = getRelationMatrixMap()[relation]
        return Transforms.euclideanDistance(vecH!!.mmul(relationMatrix).add(vecR), vecT!!.mmul(relationMatrix)) < score
    }

    override fun prepare(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): TransR {
        resetTrainingData()
        leftEntity.clear()
        rightEntity.clear()
        leftMean.clear()
        rightMean.clear()
        leftVar.clear()
        rightVar.clear()
        relationMatrixMap = emptyMap()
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
        val e1Vec = DoubleArray(m)
        val e2Vec = DoubleArray(m)
        for (ii in 0 until m) {
            for (jj in 0 until n) {
                e1Vec[ii] += a[rel][jj][ii] * entityVec[e1][jj]
                e2Vec[ii] += a[rel][jj][ii] * entityVec[e2][jj]
            }
        }
        var sum = 0.0
        if (l1Flag) {
            for (ii in 0 until m)
                sum += Math.abs(e2Vec[ii] - e1Vec[ii] - relationVec[rel][ii])
        } else {
            for (ii in 0 until m)
                sum += sqr(e2Vec[ii] - e1Vec[ii] - relationVec[rel][ii])
        }
        return sum
    }

    override fun run() {
        clearPredictionCaches()
        relationMatrixMap = emptyMap()
        relationVec = Array(relationNum) { DoubleArray(m) }
        entityVec = Array(entityNum) { DoubleArray(n) }
        a = Array(relationNum) { Array(n) { DoubleArray(m) } }
        runBlocking {
            launch(Dispatchers.Default) {
                for (i in 0 until relationNum) {
                    for (jj in 0 until n) {
                        for (ii in 0 until m) {
                            if (ii == jj) {
                                a[i][jj][ii] = 1.0
                            } else {
                                a[i][jj][ii] = 0.0
                            }
                        }
                    }
                }
            }
            launch(Dispatchers.Default) {
                for (i in 0 until relationNum) {
                    for (ii in 0 until m)
                        relationVec[i][ii] = randn(0.0, 1.0 / m.toDouble(), -1.0, 1.0)
                }
            }
            launch(Dispatchers.Default) {
                for (i in 0 until entityNum) {
                    for (ii in 0 until n)
                        entityVec[i][ii] = randn(0.0, 1.0 / n, -6.0 / Math.sqrt(n.toDouble()), 6.0 / Math.sqrt(n.toDouble()))
                    norm(entityVec[i])
                }
            }
        }
        bfgs()
    }

    private fun bfgs() {
        res = 0.0
        val batchSize = fbH.size / nbatches
        logger.info("batchsize : $batchSize")
        relationTmp = relationVec.clone()
        entityTmp = entityVec.clone()
        aTmp = a.clone()
        for (epoch in 0 until nepoch) {
            res = 0.0
            for (batch in 0 until nbatches) {
                for (k in 0 until batchSize) {
                    val i = randMax(fbH.size)
                    var j = randMax(entityNum)
                    var pr = 1000 * rightMean[fbR[i]]!! / (rightMean[fbR[i]]!! + leftMean[fbR[i]]!!)
                    if (method == 0) {
                        pr = 500.0
                    }
                    if (randMax(1000) < pr) {
                        while (ok.contains(Triple(fbH[i], fbR[i], j)))
                            j = randMax(entityNum)
                        trainKb(fbH[i], fbL[i], fbR[i], fbH[i], j, fbR[i])
                    } else {
                        while (ok.contains(Triple(j, fbR[i], fbL[i])))
                            j = randMax(entityNum)
                        trainKb(fbH[i], fbL[i], fbR[i], j, fbL[i], fbR[i])
                    }
                    runBlocking {
                        launch(Dispatchers.Default) {
                            norm(relationTmp[fbR[i]])
                        }
                        launch(Dispatchers.Default) {
                            norm(entityTmp[fbH[i]])
                        }
                        launch(Dispatchers.Default) {
                            norm(entityTmp[fbL[i]])
                        }
                        launch(Dispatchers.Default) {
                            norm(entityTmp[j])
                        }
                    }
                    norm(entityTmp[fbH[i]], aTmp[fbR[i]])
                    norm(entityTmp[fbL[i]], aTmp[fbR[i]])
                    norm(entityTmp[j], aTmp[fbR[i]])
                }
                relationVec = relationTmp
                entityVec = entityTmp
                a = aTmp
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
        for (ii in 0 until m) {
            var tmp1 = 0.0
            var tmp2 = 0.0
            runBlocking {
                launch(Dispatchers.Default) {
                    for (jj in 0 until n) {
                        tmp1 += a[rel][jj][ii] * entityVec[e1][jj]
                    }
                }
                launch(Dispatchers.Default) {
                    for (jj in 0 until n) {
                        tmp2 += a[rel][jj][ii] * entityVec[e2][jj]
                    }
                }
            }
            var x = 2 * (tmp2 - tmp1 - relationVec[rel][ii])
            if (l1Flag) {
                if (x > 0) {
                    x = 1.0
                } else {
                    x = -1.0
                }
            }
            runBlocking {
                launch(Dispatchers.Default) {
                    for (jj in 0 until n) {
                        aTmp[rel][jj][ii] -= belta * rate * x * (entityVec[e1][jj] - entityVec[e2][jj])
                    }
                }
                launch(Dispatchers.Default) {
                    for (jj in 0 until n) {
                        entityTmp[e1][jj] -= belta * rate * x * a[rel][jj][ii]
                    }
                    for (jj in 0 until n) {
                        entityTmp[e2][jj] += belta * rate * x * a[rel][jj][ii]
                    }
                }
            }
            relationTmp[rel][ii] -= belta * rate * x
        }
    }

    private fun norm(
        a: DoubleArray,
        aa: Array<DoubleArray>,
    ) {
        while (true) {
            var x = 0.0
            for (ii in 0 until m) {
                var tmp = 0.0
                for (jj in 0 until n)
                    tmp += aa[jj][ii] * a[jj]
                x += sqr(tmp)
            }
            if (x > 1) {
                val lambda = 1.0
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
            } else {
                break
            }
        }
    }

    private fun sqr(x: Double): Double {
        return x * x
    }
}
