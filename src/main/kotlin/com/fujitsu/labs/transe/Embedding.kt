package com.fujitsu.labs.transe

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

    /**
     *  学習がヘッドのエンティティの数/nbatches 回動くので, エンティティの数が少ない場合は nbatches も小さくする
     */
    protected val nbatches: Int
    protected val nepoch: Int
    protected val threads: Int
    var id2entity: MutableMap<Int, String> = mutableMapOf()
    var id2relation: MutableMap<Int, String> = mutableMapOf()
    var relationVec: Array<DoubleArray> = arrayOf()
    var entityVec: Array<DoubleArray> = arrayOf()
    protected var relationNum: Int = 0
    protected var entityNum: Int = 0
    var relation2id: MutableMap<String, Int> = mutableMapOf()
    var entity2id: MutableMap<String, Int> = mutableMapOf()

    protected var res: Double = 0.0
    protected val fbH: MutableList<Int> = mutableListOf()
    protected val fbL: MutableList<Int> = mutableListOf()
    protected val fbR: MutableList<Int> = mutableListOf()
    protected val nSqrt: Double
    protected val sixInvertNSqrt: Double
    protected val nInvert: Double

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

    fun getCluster(n: Int = 5): CentroidClustering<DoubleArray, DoubleArray> {
        return KMeans.fit(entityVec, n, 100)
    }

    fun getNearestNeighbour(predictVec: DoubleArray, topn: Int = 5): Array<Neighbor<DoubleArray, String>> {
        return getEntityTree().search(predictVec, topn).reversedArray()
    }

    private var entityTree0: KDTree<String>? = null
    fun getEntityTree(): KDTree<String> {
        if (entityTree0 == null) {
            entityTree0 = KDTree(entityVec, entities?.toTypedArray())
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
        nSqrt = Math.sqrt(n.toDouble())
        nInvert = 1.0 / n
        sixInvertNSqrt = 6.0 / nSqrt
        l1Flag = property.getProperty("l1Flag").toBoolean()
        nbatches = property.getProperty("nbatches").toInt()
        nepoch = property.getProperty("nepoch").toInt()
        threads = property.getProperty("threads")?.toInt() ?: Runtime.getRuntime().availableProcessors()
        require(threads > 0 && n > 0 && nbatches > 0 && nepoch >= 0)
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

    fun predictTail00(head: String, relation: String, entities: Set<String>): Map<String, Double> =
        restrictedTailScores(head, relation, entities).ranked()

    internal fun restrictedTailScores(head: String, relation: String, candidates: Set<String>): CandidateScores {
        val query = arrayAdd(entityVec[entity2id.getValue(head)], relationVec[relation2id.getValue(relation)])
        val names = candidates.toList()
        val ids = IntArray(names.size) { entity2id.getValue(names[it]) }
        return scoreCandidates(ids, names, threads, query.size) { euc.d(query, entityVec[it]) }
    }

    internal open fun tailScores(head: String, relation: String) = CandidateScores.fromMap(predictTail0(head, relation))
    internal open fun headScores(relation: String, tail: String) = CandidateScores.fromMap(predictHead0(relation, tail))
    internal open fun relationScores(head: String, tail: String) = CandidateScores.fromMap(predictRelation0(head, tail))

    internal fun candidateScores(entityCandidates: Boolean, work: Int, excluded: Set<String> = emptySet(), score: (Int) -> Double): CandidateScores {
        val namesById = if (entityCandidates) id2entity else id2relation
        val count = if (entityCandidates) entityVec.size else relationVec.size
        val ids = (0 until count).filter { namesById.getValue(it) !in excluded }.toIntArray()
        val names = ids.map { namesById.getValue(it) }
        return scoreCandidates(ids, names, threads, work, score)
    }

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
        val query = entityVec[entity2id.getValue(node)]
        return candidateScores(true, query.size) { euc.d(query, entityVec[it]) }.ranked { it > score }
    }

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     * @param score コサイン類似度がminScoreより大きい場合に出力
     */
    open fun predictTail(head: String, relation: String, score: Double): Map<String, Double> =
        tailScores(head, relation).ranked { it < score }

    /**
     * ヘッドとテールからリレーションを予測するメソッド.
     * @param score コサイン類似度がminScoreより大きい場合に出力
     */
    open fun predictRelation(head: String, tail: String, score: Double): Map<String, Double> =
        relationScores(head, tail).ranked { it < score }

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     * @param score コサイン類似度がminScoreより大きい場合に出力
     */
    open fun predictHead(relation: String, tail: String, score: Double): Map<String, Double> =
        headScores(relation, tail).ranked { it < score }

    protected fun randn(miu: Double, sigma: Double, min: Double, max: Double): Double {
        val random = ThreadLocalRandom.current()
        var value: Double
        do {
            value = miu + sigma * random.nextGaussian()
        } while (value < min || value > max)
        return value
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
        if (x > 1)
            for (ii in a.indices)
                a[ii] /= x
    }

    protected fun prepareGraph(entities: List<String>, relations: List<String>, triples: List<Triple<String, String, String>>) {
        this.entities = entities.toList()
        this.relations = relations.toList()
        entity2id.clear()
        id2entity.clear()
        relation2id.clear()
        id2relation.clear()
        entities.forEachIndexed { index, name ->
            entity2id[name] = index
            id2entity[index] = name
        }
        relations.forEachIndexed { index, name ->
            relation2id[name] = index
            id2relation[index] = name
        }
        fbH.clear()
        fbL.clear()
        fbR.clear()
        for ((head, tail, relation) in triples) {
            fbH.add(entity2id.getValue(head))
            fbL.add(entity2id.getValue(tail))
            fbR.add(relation2id.getValue(relation))
        }
        entityNum = entities.size
        relationNum = relations.size
        clearPredictionCaches()
    }

    private fun clearPredictionCaches() {
        entityTree0 = null
        relationTree0 = null
    }

    protected fun restoreGraphMetadata() {
        entityNum = entityVec.size
        relationNum = relationVec.size
        entities = List(entityNum) { id2entity.getValue(it) }
        relations = List(relationNum) { id2relation.getValue(it) }
        fbH.clear()
        fbL.clear()
        fbR.clear()
        clearPredictionCaches()
    }

    protected fun trainInParallel(scratchWidth: Int, update: (Int, Int, Int, Int, Boolean, Array<DoubleArray>) -> Double) {
        clearPredictionCaches()
        CoroutineTraining(fbH.toIntArray(), fbR.toIntArray(), fbL.toIntArray(), entityNum, relationNum, method != 0)
            .run(nepoch, nbatches, threads, scratchWidth, update) { epoch, loss ->
                res = loss
                logger.info { "epoch:$epoch $loss" }
            }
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
