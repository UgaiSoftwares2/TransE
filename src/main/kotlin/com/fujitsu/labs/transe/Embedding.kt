package com.fujitsu.labs.transe

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import mu.KotlinLogging
import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.linalg.ops.transforms.Transforms
import smile.neighbor.KDTree
import smile.neighbor.LSH
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.ObjectInputStream
import java.io.ObjectOutputStream
import java.io.InputStream
import java.util.Properties
import java.util.concurrent.ThreadLocalRandom
import java.util.SplittableRandom

abstract class Embedding {

    private val logger = KotlinLogging.logger {}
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
    val relation2id: MutableMap<String, Int> = mutableMapOf()
    val entity2id: MutableMap<String, Int> = mutableMapOf()
    protected val entity2num: MutableMap<Int, Int> = mutableMapOf()

    protected val ok: MutableSet<Triple<Int, Int, Int>> = mutableSetOf()
    protected var res: Double = 0.0
    protected val fbH: MutableList<Int> = mutableListOf()
    protected val fbL: MutableList<Int> = mutableListOf()
    protected val fbR: MutableList<Int> = mutableListOf()

    var entityNdMap0: Map<String, INDArray> = mapOf()
    var relationNdMap0: Map<String, INDArray> = mapOf()
    private val srandom = SplittableRandom(System.currentTimeMillis())
    var entities: List<String>? = null
    var relations: List<String>? = null

    protected var relationTree0: KDTree<String>? = null
    protected val lockR = Any()

    open fun getRelationTree(): KDTree<String> {
        synchronized(lockR) {
            if (relationTree0 == null) {
                relationTree0 = KDTree(relationVec, relations!!.toTypedArray())
            }
        }
        return relationTree0!!
    }

    private var entityTree0: KDTree<String>? = null
    private val lock0 = Any()

    fun getEntityTree(): KDTree<String> {
        synchronized(lock0) {
            if (entityTree0 == null) {
                entityTree0 = KDTree(entityVec, entities!!.toTypedArray())
            }
        }
        return entityTree0!!

    }

    fun arrayAdd(d1: DoubleArray, d2: DoubleArray): DoubleArray {
        val ret = DoubleArray(d1.size)
        for (i in 0 until d1.size) {
            ret[i] = d1[i] + d2[i]
        }
        return ret
    }

    fun arraySub(d1: DoubleArray, d2: DoubleArray): DoubleArray {
        val ret = DoubleArray(d1.size)
        for (i in 0 until d1.size) {
            ret[i] = d1[i] - d2[i]
        }
        return ret
    }


    fun getEntityNdMap(): Map<String, INDArray> {
        synchronized(entityNdMap0) {
            if (entityNdMap0.isEmpty()) {
                entityNdMap0 = id2entity.asIterable().associate { it.value to Nd4j.create(entityVec[it.key]) }.toMap()
            }
        }
        return entityNdMap0
    }

    fun getRelationNdMap(): Map<String, INDArray> {
        synchronized(relationNdMap0) {
            if (relationNdMap0.isEmpty()) {
                relationNdMap0 = id2relation.asIterable().associate { it.value to Nd4j.create(relationVec[it.key]) }.toMap()
            }
        }
        return relationNdMap0
    }

    /**
     * デフォルトプロパティによる初期化
     */
    constructor() : this(ClassLoader.getSystemResource("params.properties").openStream())

    /**
     * 指定されたファイルのプロパティによる初期化
     */
    constructor(fileName: String) : this(FileInputStream(fileName))

    private constructor(stream: InputStream) {
        val property = Properties()
        property.load(stream)
        logger.debug(property.toString())
        rate = property.getProperty("rate").toDouble()
        method = property.getProperty("method").toInt()
        margin = property.getProperty("margin").toDouble()
        n = property.getProperty("n").toInt()
        l1Flag = property.getProperty("l1Flag").toBoolean()
        nbatches = property.getProperty("nbatches").toInt()
        nepoch = property.getProperty("nepoch").toInt()
    }

    abstract fun run()
    abstract fun prepare(entities: List<String>, relations: List<String>, triples: List<Triple<String, String, String>>): Embedding

    /**
     * ヘッドとテールからリレーションを予測するメソッド.
     */
    abstract fun predictRelation0(head: String, tail: String): Map<String, Double>

    /**
     * リレーションとテールからヘッドを予測するメソッド.
     */
    abstract fun predictHead0(relation: String, tail: String): Map<String, Double>

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     */
    abstract fun predictTail0(head: String, relation: String): Map<String, Double>

    /**
     *　3つ組がナレッジグラフに含まれていそうかどうか予測するメソッド.
     */
    abstract fun classify(head: String, relation: String, tail: String, score: Double): Boolean

    fun predict(head: String, relation: String, tail: String, location: String, score: Double): Map<String, Double> {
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
     * 類似エンティティの検索
     */
    fun getNeighbours(node: String, score: Double): Map<String, Double> {
        val map: MutableMap<String, Double> = mutableMapOf()
        val vecC = getEntityNdMap()[node]!!
        val entityMap = getEntityNdMap()
        runBlocking {
            entityMap.forEach {
                launch(Dispatchers.Default) {
                    val predict = Transforms.euclideanDistance(vecC, entityMap[it.key]!!)
                    if (predict > score) {
                        synchronized(map) {
                            map[it.key] = predict
                        }
                    }
                }
            }
        }
        return map.toList().sortedBy { it.second }.associate { it.first to it.second }.toMap()
    }

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     * @param score コサイン類似度がminScoreより大きい場合に出力
     */
    open fun predictTail(head: String, relation: String, score: Double): Map<String, Double> =
            predictTail0(head, relation).filter {
                it.value < score
            }

    /**
     * ヘッドとテールからリレーションを予測するメソッド.
     * @param score コサイン類似度がminScoreより大きい場合に出力
     */
    open fun predictRelation(head: String, tail: String, score: Double): Map<String, Double> =
            predictRelation0(head, tail).filter {
                it.value < score
            }

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     * @param score コサイン類似度がminScoreより大きい場合に出力
     */
    open fun predictHead(relation: String, tail: String, score: Double): Map<String, Double> =
            predictHead0(relation, tail).filter {
                it.value < score
            }

    protected fun rand(min: Double, max: Double): Double = min + (max - min) * ThreadLocalRandom.current().nextDouble()

    protected fun normal(x: Double, miu: Double, sigma: Double): Double {
        return 1.0 / Math.sqrt(2.0 * Math.PI) / sigma * Math.exp(-1.0 * (x - miu) * (x - miu) / (2.0 * sigma * sigma))
    }

    protected fun randn(miu: Double, sigma: Double, min: Double, max: Double): Double {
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

    open protected fun norm(a: DoubleArray) {
        val x = vecLen(a)
        if (x > 1)
            for (ii in a.indices)
                a[ii] /= x
    }

    protected fun randMax(x: Int): Int = (srandom.nextDouble() * x).toInt()

    protected fun add(e1: Int, e2: Int, r: Int) {
        fbH.add(e1)
        fbR.add(r)
        fbL.add(e2)
        ok.add(Triple(e1, r, e2))
    }

    /**
     * 学習したベクトルをファイルに保存する.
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

    /**
     * 学習済みベクトルを読み込む.
     */
    fun loadVectors(fileName: String) {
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
        oos.close()
    }
}
