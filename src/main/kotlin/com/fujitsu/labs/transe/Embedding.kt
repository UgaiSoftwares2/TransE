package com.fujitsu.labs.transe

import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import mu.KotlinLogging
import smile.clustering.CentroidClustering
import smile.clustering.KMeans
import smile.math.distance.EuclideanDistance
import smile.neighbor.KDTree
import smile.neighbor.Neighbor
import java.io.FileInputStream
import java.io.InputStream
import java.util.Properties
import java.util.concurrent.ThreadLocalRandom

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
    protected val threads: Int

    /**
     *  学習がヘッドのエンティティの数/nbatches 回動くので, エンティティの数が少ない場合は nbatches も小さくする
     */
    protected val nbatches: Int
    protected val nepoch: Int
    val predictionDispatcher: CoroutineDispatcher
    var id2entity: MutableMap<Int, String> = mutableMapOf()
    var id2relation: MutableMap<Int, String> = mutableMapOf()
    var relationVec: Array<DoubleArray> = arrayOf()
    var entityVec: Array<DoubleArray> = arrayOf()
    protected var relationNum: Int = 0
    protected var entityNum: Int = 0
    var relation2id: MutableMap<String, Int> = mutableMapOf()
    var entity2id: MutableMap<String, Int> = mutableMapOf()
    protected val entity2num: MutableMap<Int, Int> = mutableMapOf()

    protected val ok: MutableSet<Triple<Int, Int, Int>> = mutableSetOf()
    protected var res: Double = 0.0
    protected val fbH: MutableList<Int> = mutableListOf()
    protected val fbL: MutableList<Int> = mutableListOf()
    protected val fbR: MutableList<Int> = mutableListOf()

    var entities: List<String>? = null
    var relations: List<String>? = null

    protected val euc = EuclideanDistance()
    protected val initbatch = 10000

    protected var relationTree0: KDTree<String>? = null

    open fun getRelationTree(): KDTree<String> {
        if (relationTree0 == null) {
            relationTree0 = KDTree(relationVec, relations?.toTypedArray())
        }
        return relationTree0!!
    }

    fun getCluster(n: Int = 5): CentroidClustering<DoubleArray, DoubleArray> = KMeans.fit(entityVec, n, 100)

    fun getNearestNeighbour(
        predictVec: DoubleArray,
        topn: Int = 5,
    ): Array<Neighbor<DoubleArray, String>> = getEntityTree().search(predictVec, topn).reversedArray()

    private var entityTree0: KDTree<String>? = null

    protected fun clearEmbeddingTrees() {
        entityTree0 = null
        relationTree0 = null
    }

    internal fun prepareFastGraph(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): List<FastTransXTrainer.TrainingTriple> {
        val entityNames = entities.distinct()
        val relationNames = relations.distinct()
        val entityIds = entityNames.withIndex().associate { it.value to it.index }
        val relationIds = relationNames.withIndex().associate { it.value to it.index }
        val indexed =
            triples.distinct().map { (head, tail, relation) ->
                FastTransXTrainer.TrainingTriple(
                    requireNotNull(entityIds[head]) { "Unknown training entity: $head" },
                    requireNotNull(relationIds[relation]) { "Unknown training relation: $relation" },
                    requireNotNull(entityIds[tail]) { "Unknown training entity: $tail" },
                )
            }
        this.entities = entityNames
        this.relations = relationNames
        entityNum = entityNames.size
        relationNum = relationNames.size
        entity2id = entityIds.toMutableMap()
        relation2id = relationIds.toMutableMap()
        id2entity = entityNames.withIndex().associate { it.index to it.value }.toMutableMap()
        id2relation = relationNames.withIndex().associate { it.index to it.value }.toMutableMap()
        entityVec = emptyArray()
        relationVec = emptyArray()
        clearEmbeddingTrees()
        return indexed
    }

    protected fun rankProjectedCandidates(
        identifiers: Map<Int, String>,
        parallel: Boolean = false,
        score: (Int) -> Double,
    ): Map<String, Double> {
        val scores = DoubleArray(identifiers.size)
        if (parallel && identifiers.size > threads && threads > 1) {
            val workers = minOf(threads, identifiers.size)
            val chunk = (identifiers.size - 1) / workers + 1
            runBlocking {
                for (start in scores.indices step chunk) {
                    launch(predictionDispatcher) {
                        for (i in start until minOf(scores.size, start + chunk)) scores[i] = score(i)
                    }
                }
            }
        } else {
            for (i in scores.indices) scores[i] = score(i)
        }
        return scores.indices.sortedBy { scores[it] }.associate { identifiers.getValue(it) to scores[it] }
    }

    fun getEntityTree(): KDTree<String> {
        if (entityTree0 == null) {
            entityTree0 = KDTree(entityVec, entities?.toTypedArray())
        }
        return entityTree0!!
    }

    fun arrayAdd(
        d1: DoubleArray,
        d2: DoubleArray,
    ): DoubleArray {
        val ret = DoubleArray(d1.size)
        for (i in 0 until d1.size) {
            ret[i] = d1[i] + d2[i]
        }
        return ret
    }

    fun arraySub(
        d1: DoubleArray,
        d2: DoubleArray,
    ): DoubleArray {
        val ret = DoubleArray(d1.size)
        for (i in 0 until d1.size) {
            ret[i] = d1[i] - d2[i]
        }
        return ret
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
        logger.debug { property.toString() }
        rate = property.getProperty("rate").toDouble()
        method = property.getProperty("method").toInt()
        margin = property.getProperty("margin").toDouble()
        n = property.getProperty("n").toInt()
        l1Flag = property.getProperty("l1Flag").toBoolean()
        nbatches = property.getProperty("nbatches").toInt()
        nepoch = property.getProperty("nepoch").toInt()
        threads = property.getProperty("threads")?.toInt() ?: Runtime.getRuntime().availableProcessors()
        predictionDispatcher = Dispatchers.Default.limitedParallelism(threads.coerceAtLeast(1))
    }

    abstract fun run()

    abstract fun prepare(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): Embedding

    /**
     * ヘッドとテールからリレーションを予測するメソッド.
     */
    abstract fun predictRelation0(
        head: String,
        tail: String,
    ): Map<String, Double>

    /**
     * リレーションとテールからヘッドを予測するメソッド.
     */
    abstract fun predictHead0(
        relation: String,
        tail: String,
    ): Map<String, Double>

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     */
    abstract fun predictTail0(
        head: String,
        relation: String,
    ): Map<String, Double>

    /**
     *　3つ組がナレッジグラフに含まれていそうかどうか予測するメソッド.
     */
    abstract fun classify(
        head: String,
        relation: String,
        tail: String,
        score: Double,
    ): Boolean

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
     * 類似エンティティの検索
     */
    fun getNeighbours(
        node: String,
        score: Double,
    ): Map<String, Double> {
        val map: MutableMap<String, Double> = mutableMapOf()
        val vecC = entityVec[entity2id[node]!!]
        runBlocking {
            entityVec.forEachIndexed { index, value ->
                launch(predictionDispatcher) {
                    val predict = euc.d(vecC, value)
                    if (predict > score) {
                        synchronized(map) {
                            map[id2entity[index]!!] = predict
                        }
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
     * ヘッドとリレーションからテールを予測するメソッド.
     * @param score コサイン類似度がminScoreより大きい場合に出力
     */
    open fun predictTail(
        head: String,
        relation: String,
        score: Double,
    ): Map<String, Double> =
        predictTail0(head, relation).filter {
            it.value < score
        }

    /**
     * ヘッドとテールからリレーションを予測するメソッド.
     * @param score コサイン類似度がminScoreより大きい場合に出力
     */
    open fun predictRelation(
        head: String,
        tail: String,
        score: Double,
    ): Map<String, Double> =
        predictRelation0(head, tail).filter {
            it.value < score
        }

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     * @param score コサイン類似度がminScoreより大きい場合に出力
     */
    open fun predictHead(
        relation: String,
        tail: String,
        score: Double,
    ): Map<String, Double> =
        predictHead0(relation, tail).filter {
            it.value < score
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

    protected open fun norm(a: DoubleArray) {
        val x = vecLen(a)
        if (x > 1) {
            for (ii in a.indices) {
                a[ii] /= x
            }
        }
    }

    protected fun randMax(x: Int): Int = ThreadLocalRandom.current().nextInt(x)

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
     * 学習したベクトルをファイルに保存する.
     * @param fileName 保存するファイル名.
     */
    abstract fun saveVectors(fileName: String)

    /**
     * 学習済みベクトルを読み込む.
     */
    abstract fun loadVectors(fileName: String)
}
