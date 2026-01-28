package com.fujitsu.labs.transe

import kotlinx.coroutines.runBlocking
import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.linalg.ops.transforms.Transforms
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.InputStream
import java.io.ObjectInputStream
import java.io.ObjectOutputStream
import java.util.Properties
import java.util.SplittableRandom
import java.util.concurrent.ThreadLocalRandom

abstract class Embedding {
    protected val property = Properties()
    protected val l1Flag: Boolean

    /**
     * Dimension
     */
    protected val n: Int
    protected val method: Int
    protected val rate: Double
    protected val margin: Double

    /**
     *  学習がヘッドのエンティティの数/nbatches 回動くので, エンティティの数が少ない場合は nbatches も小さくする
     */
    protected val nbatches: Int
    protected val nepoch: Int
    protected var id2entity: MutableMap<Int, String> = mutableMapOf()
    protected var id2relation: MutableMap<Int, String> = mutableMapOf()
    protected var relationVec: Array<DoubleArray> = arrayOf()
    var entityVec: Array<DoubleArray> = arrayOf()
    protected var relationNum: Int = 0
    protected var entityNum: Int = 0
    protected val relation2id: MutableMap<String, Int> = mutableMapOf()
    protected val entity2id: MutableMap<String, Int> = mutableMapOf()
    protected val entity2num: MutableMap<Int, Int> = mutableMapOf()

    protected val ok: MutableSet<Triple<Int, Int, Int>> = mutableSetOf()
    protected var res: Double = 0.0
    protected val fbH: MutableList<Int> = mutableListOf()
    protected val fbL: MutableList<Int> = mutableListOf()
    protected val fbR: MutableList<Int> = mutableListOf()

    private var entityNdMap0: Map<String, INDArray> = mapOf()
    private var relationNdMap0: Map<String, INDArray> = mapOf()
    private val srandom = SplittableRandom(System.currentTimeMillis())

    private fun getEntityNdMap(): Map<String, INDArray> {
        if (entityNdMap0.isEmpty()) {
            entityNdMap0 = id2entity.asIterable().associate { it.value to Nd4j.create(entityVec[it.key]) }.toMap()
        }
        return entityNdMap0
    }

    private fun getRelationNdMap(): Map<String, INDArray> {
        if (relationNdMap0.isEmpty()) {
            relationNdMap0 = id2relation.asIterable().associate { it.value to Nd4j.create(relationVec[it.key]) }.toMap()
        }
        return relationNdMap0
    }

    constructor() : this(ClassLoader.getSystemResource("params.properties").openStream())

    constructor(fileName: String) : this(FileInputStream(fileName))

    private constructor(stream: InputStream) {
        property.load(stream)
        rate = property.getProperty("rate").toDouble()
        method = property.getProperty("method").toInt()
        margin = property.getProperty("margin").toDouble()
        n = property.getProperty("n").toInt()
        l1Flag = property.getProperty("l1Flag").toBoolean()
        nbatches = property.getProperty("nbatches").toInt()
        nepoch = property.getProperty("nepoch").toInt()
    }

    abstract fun run()

    abstract fun prepare(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): Embedding

    fun predict(
        head: String,
        relation: String,
        tail: String,
        location: String,
        score: Double,
    ): Map<String, Double> {
        if (location.equals("tail")) {
            return predictTail(head, relation, score)
        } else if (location.equals("relation")) {
            return predictRelation(head, tail, score)
        } else if (location.equals("head")) {
            return predictHead(relation, tail, score)
        } else {
            return mapOf()
        }
    }

    /**
     * ヘッドとテールからリレーションを予測するメソッド.
     */
    private fun predictRelation0(
        head: String,
        tail: String,
    ): Map<String, Double> {
        val entityMap = getEntityNdMap()
        val relationMap = getRelationNdMap()
        val vecA = entityMap[head]
        val vecR1 = entityMap[tail]
        //    val r = vecA + vecR1
        val vecC = vecR1!!.sub(vecA)
        val map: MutableMap<String, Double> = mutableMapOf()
        runBlocking {
            relationMap.forEach {
                map[it.key] = Transforms.cosineSim(vecC, relationMap[it.key]!!)
            }
        }
        return map
            .toList()
            .sortedBy { (_, value) -> value }
            .reversed()
            .toMap()
    }

    /**
     * リレーションとテールからヘッドを予測するメソッド.
     */
    private fun predictHead0(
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
                map[it.key] = Transforms.cosineSim(vecC, entityMap[it.key]!!)
            }
        }
        return map
            .toList()
            .sortedBy { (_, value) -> value }
            .reversed()
            .toMap()
    }

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     */
    fun predictTail0(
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
                map[it.key] = Transforms.cosineSim(vecC, entityMap[it.key]!!)
            }
        }
        return map
            .toList()
            .sortedBy { (_, value) -> value }
            .reversed()
            .toMap()
    }

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     * @param minScore コサイン類似度がminScoreより大きい場合に出力
     */
    fun predictTail(
        head: String,
        relation: String,
        minScore: Double,
    ): Map<String, Double> {
        val r: MutableMap<String, Double> = mutableMapOf()
        val tails = predictTail0(head, relation)
        tails.forEach {
            if (it.value <= minScore) {
                return r
            } else {
                r[it.key] = it.value
            }
        }
        return r
    }

    /**
     * ヘッドとテールからリレーションを予測するメソッド.
     * @param minScore コサイン類似度がminScoreより大きい場合に出力
     */
    private fun predictRelation(
        head: String,
        tail: String,
        minScore: Double,
    ): Map<String, Double> {
        val r: MutableMap<String, Double> = mutableMapOf()
        val heads = predictRelation0(head, tail)
        heads.forEach {
            if (it.value <= minScore) {
                return r
            } else {
                r[it.key] = it.value
            }
        }
        return r
    }

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     * @param minScore コサイン類似度がminScoreより大きい場合に出力
     */
    private fun predictHead(
        relation: String,
        tail: String,
        minScore: Double,
    ): Map<String, Double> {
        val r: MutableMap<String, Double> = mutableMapOf()
        val heads = predictHead0(relation, tail)
        heads.forEach {
            if (it.value <= minScore) {
                return r
            } else {
                r[it.key] = it.value
            }
        }
        return r
    }

    protected fun rand(
        min: Double,
        max: Double,
    ): Double = min + (max - min) * ThreadLocalRandom.current().nextDouble()

    protected fun normal(
        x: Double,
        miu: Double,
        sigma: Double,
    ): Double = 1.0 / Math.sqrt(2.0 * Math.PI) / sigma * Math.exp(-1.0 * (x - miu) * (x - miu) / (2.0 * sigma * sigma))

    protected fun randn(
        miu: Double,
        sigma: Double,
        min: Double,
        max: Double,
    ): Double {
        var x: Double
        var y: Double
        var dScope: Double
        do {
            x = rand(min, max)
            y = normal(x, miu, sigma)
            dScope = rand(0.0, normal(miu, miu, sigma))
        } while (dScope > y)
        return x
    }

    protected fun vecLen(a: DoubleArray): Double {
        var ret = 0.0
        a.forEach {
            ret += it * it
        }
        return Math.sqrt(ret)
    }

    protected fun norm(a: DoubleArray) {
        val x = vecLen(a)
        if (x > 1) {
            for (ii in a.indices) {
                a[ii] /= x
            }
        }
    }

    protected fun randMax(x: Int): Int = (srandom.nextDouble() * x).toInt()

    protected fun add(
        e1: Int,
        e2: Int,
        r: Int,
    ) {
        fbH.add(e1)
        fbR.add(r)
        fbL.add(e2)
        ok.add(Triple(e1, r, e2))
    }

    /**
     * 予測したベクトルをファイルに保存する.
     * @param fileName 保存するファイル名.
     */
    fun saveVectors(fileName: String) {
        val oos = ObjectOutputStream(FileOutputStream(fileName))
        oos.writeObject(entityVec)
        oos.writeObject(relationVec)
        oos.writeObject(id2entity)
        oos.writeObject(id2relation)
        oos.close()
    }

    fun loadVectors(fileName: String) {
        val oos = ObjectInputStream(FileInputStream(fileName))
        var x = oos.readObject()
        if (x is Array<*>) {
            val tmp = x.mapNotNull { it as? DoubleArray }.toTypedArray()
            if (tmp.size == x.size) {
                entityVec = tmp
            }
        }
        x = oos.readObject()
        if (x is Array<*>) {
            val tmp = x.mapNotNull { it as? DoubleArray }.toTypedArray()
            if (tmp.size == x.size) {
                relationVec = tmp
            }
        }
        x = oos.readObject()
        if (x is Map<*, *>) {
            val tmp = mutableMapOf<Int, String>()
            var valid = true
            for ((k, v) in x) {
                if (k is Int && v is String) {
                    tmp[k] = v
                } else {
                    valid = false
                    break
                }
            }
            if (valid) {
                id2entity = tmp
            }
        }
        x = oos.readObject()
        if (x is Map<*, *>) {
            val tmp = mutableMapOf<Int, String>()
            var valid = true
            for ((k, v) in x) {
                if (k is Int && v is String) {
                    tmp[k] = v
                } else {
                    valid = false
                    break
                }
            }
            if (valid) {
                id2relation = tmp
            }
        }
        oos.close()
    }
}
