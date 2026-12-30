package com.fujitsu.labs.transe

import mu.KotlinLogging
import smile.clustering.CentroidClustering
import smile.math.distance.EuclideanDistance
import smile.neighbor.Neighbor
import java.io.EOFException
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStream
import java.io.ObjectInputStream
import java.io.ObjectOutputStream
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
    internal val evaluationThreads: Int get() = threads
    internal val adam: SparseAdam?
    var id2entity: MutableMap<Int, String> = mutableMapOf()
    var id2relation: MutableMap<Int, String> = mutableMapOf()
    var relationVec: Array<DoubleArray> = arrayOf()
    var entityVec: Array<DoubleArray> = arrayOf()
    protected var relationNum: Int = 0
    protected var entityNum: Int = 0
    var relation2id: MutableMap<String, Int> = mutableMapOf()
    var entity2id: MutableMap<String, Int> = mutableMapOf()

    protected var res: Double = 0.0
    protected var fbH = IntArray(0)
        private set
    protected var fbL = IntArray(0)
        private set
    protected var fbR = IntArray(0)
        private set
    private var trainingSampler: CoroutineTraining? = null
    protected val nSqrt: Double
    protected val sixInvertNSqrt: Double
    protected val nInvert: Double

    var entities: List<String>? = null
    var relations: List<String>? = null

    protected val euc = EuclideanDistance()
    protected val initbatch = 10000

    fun getRelationSearch(): ParallelLinearSearch = ParallelLinearSearch(relationVec, id2relation)

    fun getEntitySearch(): ParallelLinearSearch = ParallelLinearSearch(entityVec, id2entity)

    // Retain the original entry points for callers that use search() directly.
    open fun getRelationTree(): ParallelLinearSearch = getRelationSearch()

    fun getEntityTree(): ParallelLinearSearch = getEntitySearch()

    fun getCluster(n: Int = 5): CentroidClustering<DoubleArray, DoubleArray> = sampledKMeans(entityVec, n)

    fun getNearestNeighbour(
        predictVec: DoubleArray,
        topn: Int = 5,
    ): Array<Neighbor<DoubleArray, String>> {
        if (topn <= 0 || entityVec.isEmpty()) return emptyArray()
        return getEntitySearch().search(predictVec, topn).reversedArray()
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

    private constructor(stream: InputStream) : this(Properties().apply { stream.use { load(it) } })

    protected constructor(property: Properties) {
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
        adam =
            when (property.getProperty("optimizer", "default").trim().lowercase()) {
                "default" -> null
                "adam" -> SparseAdam(rate)
                else -> throw IllegalArgumentException("optimizer must be default or adam")
            }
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

    fun predictTail00(
        head: String,
        relation: String,
        entities: Set<String>,
    ): Map<String, Double> = restrictedTailScores(head, relation, entities).ranked()

    internal open fun restrictedTailScores(
        head: String,
        relation: String,
        candidates: Set<String>,
        parallelism: Int = threads,
    ): CandidateScores {
        val query = arrayAdd(entityVec[entity2id.getValue(head)], relationVec[relation2id.getValue(relation)])
        val names = candidates.toList()
        val ids = IntArray(names.size) { entity2id.getValue(names[it]) }
        return scoreCandidates(ids, names, parallelism, query.size) { euc.d(query, entityVec[it]) }
    }

    internal open fun tailScores(
        head: String,
        relation: String,
        parallelism: Int = threads,
    ) = CandidateScores.fromMap(predictTail0(head, relation))

    internal open fun headScores(
        relation: String,
        tail: String,
        parallelism: Int = threads,
    ) = CandidateScores.fromMap(predictHead0(relation, tail))

    internal open fun relationScores(
        head: String,
        tail: String,
        parallelism: Int = threads,
    ) = CandidateScores.fromMap(predictRelation0(head, tail))

    internal fun candidateScores(
        entityCandidates: Boolean,
        work: Int,
        excluded: Set<String> = emptySet(),
        parallelism: Int = threads,
        score: (Int) -> Double,
    ): CandidateScores = candidateScoresWithWorker(entityCandidates, work, excluded, parallelism) { score }

    internal fun candidateScoresWithWorker(
        entityCandidates: Boolean,
        work: Int,
        excluded: Set<String> = emptySet(),
        parallelism: Int = threads,
        createScorer: () -> (Int) -> Double,
    ): CandidateScores {
        val namesById = if (entityCandidates) id2entity else id2relation
        val count = if (entityCandidates) entityVec.size else relationVec.size
        val ids = IntArray(count)
        val names = ArrayList<String>(count)
        for (id in 0 until count) {
            val name = namesById.getValue(id)
            if (name in excluded) continue
            ids[names.size] = id
            names.add(name)
        }
        val candidates = if (names.size == count) ids else ids.copyOf(names.size)
        return scoreCandidatesWithWorker(candidates, names, parallelism, work, createScorer)
    }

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
        val query = entityVec[entity2id.getValue(node)]
        return candidateScores(true, query.size) { euc.d(query, entityVec[it]) }.ranked { it > score }
    }

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     * @param score コサイン類似度がminScoreより大きい場合に出力
     */
    open fun predictTail(
        head: String,
        relation: String,
        score: Double,
    ): Map<String, Double> = tailScores(head, relation).ranked { it < score }

    /**
     * ヘッドとテールからリレーションを予測するメソッド.
     * @param score コサイン類似度がminScoreより大きい場合に出力
     */
    open fun predictRelation(
        head: String,
        tail: String,
        score: Double,
    ): Map<String, Double> = relationScores(head, tail).ranked { it < score }

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     * @param score コサイン類似度がminScoreより大きい場合に出力
     */
    open fun predictHead(
        relation: String,
        tail: String,
        score: Double,
    ): Map<String, Double> = headScores(relation, tail).ranked { it < score }

    protected fun randn(
        miu: Double,
        sigma: Double,
        min: Double,
        max: Double,
    ): Double {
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
        if (x > 1) {
            for (ii in a.indices) {
                a[ii] /= x
            }
        }
    }

    protected fun prepareGraph(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ) {
        val entityNames = entities.toList()
        val relationNames = relations.toList()
        val entityIds = LinkedHashMap<String, Int>(entityNames.size)
        val entitiesById = LinkedHashMap<Int, String>(entityNames.size)
        val relationIds = LinkedHashMap<String, Int>(relationNames.size)
        val relationsById = LinkedHashMap<Int, String>(relationNames.size)
        entityNames.forEachIndexed { index, name ->
            entityIds[name] = index
            entitiesById[index] = name
        }
        relationNames.forEachIndexed { index, name ->
            relationIds[name] = index
            relationsById[index] = name
        }
        val samples = if (triples is java.util.RandomAccess) triples else triples.toList()
        val heads = IntArray(samples.size)
        val tails = IntArray(samples.size)
        val predicates = IntArray(samples.size)
        val encodingThreads = if (samples.size >= 4096) threads else 1
        parallelRowRanges(samples.size, encodingThreads) { start, end ->
            for (i in start until end) {
                val (head, tail, relation) = samples[i]
                heads[i] = entityIds.getValue(head)
                tails[i] = entityIds.getValue(tail)
                predicates[i] = relationIds.getValue(relation)
            }
        }
        // Publish only after every range has been encoded. The arrays are read-only during training.
        this.entities = entityNames
        this.relations = relationNames
        entity2id = entityIds
        id2entity = entitiesById
        relation2id = relationIds
        id2relation = relationsById
        fbH = heads
        fbL = tails
        fbR = predicates
        entityNum = entityNames.size
        relationNum = relationNames.size
        trainingSampler = null
    }

    /** TransR pretraining uses exactly the same graph and corruption distribution as its TransE model. */
    internal fun copyPreparedGraphFrom(source: Embedding) {
        entities = source.entities?.toList()
        relations = source.relations?.toList()
        entity2id = source.entity2id.toMutableMap()
        id2entity = source.id2entity.toMutableMap()
        relation2id = source.relation2id.toMutableMap()
        id2relation = source.id2relation.toMutableMap()
        entityNum = source.entityNum
        relationNum = source.relationNum
        fbH = source.fbH
        fbL = source.fbL
        fbR = source.fbR
        trainingSampler = if (method == source.method) source.batchSampler() else null
    }

    protected fun restoreGraphMetadata() {
        entityNum = entityVec.size
        relationNum = relationVec.size
        entities = List(entityNum) { id2entity.getValue(it) }
        relations = List(relationNum) { id2relation.getValue(it) }
        fbH = IntArray(0)
        fbL = IntArray(0)
        fbR = IntArray(0)
        trainingSampler = null
    }

    protected fun trainInParallel(
        scratchWidth: Int,
        update: (Int, Int, Int, Int, Boolean, Array<DoubleArray>) -> Double,
    ) {
        batchSampler().run(nepoch, nbatches, threads, scratchWidth, update) { epoch, loss ->
            res = loss
            logger.info { "epoch:$epoch $loss" }
        }
    }

    protected fun rand(
        min: Double,
        max: Double,
    ): Double = min + (max - min) * ThreadLocalRandom.current().nextDouble()

    internal fun batchSampler(): CoroutineTraining =
        trainingSampler ?: CoroutineTraining(
            fbH,
            fbR,
            fbL,
            entityNum,
            relationNum,
            method != 0,
            threads,
        ).also { trainingSampler = it }

    internal fun samplesInBatch(batch: Int): Int = fbH.size / nbatches + if (batch < fbH.size % nbatches) 1 else 0

    internal fun updateGradients(gradients: BatchGradients) {
        res += gradients.loss
        for ((parameter, gradient) in gradients.rows) {
            if (adam != null) {
                adam.update(parameter, gradient)
            } else {
                for (i in parameter.indices) parameter[i] -= rate * gradient[i]
            }
        }
    }

    protected fun initializeRows(
        count: Int,
        initialize: () -> DoubleArray,
    ): Array<DoubleArray> {
        val rows = Array(count) { DoubleArray(0) }
        parallelRows(count, threads) { rows[it] = initialize() }
        return rows
    }

    protected fun vectorDistance(
        first: DoubleArray,
        second: DoubleArray,
        squaredL2: Boolean = false,
    ): Double {
        var sum = 0.0
        if (l1Flag) {
            for (i in first.indices) sum += kotlin.math.abs(first[i] - second[i])
            return sum
        }
        for (i in first.indices) {
            val difference = first[i] - second[i]
            sum += difference * difference
        }
        return if (squaredL2) sum else kotlin.math.sqrt(sum)
    }

    // The aligned models use the same serialization layout as TransU. The earlier coroutine
    // layout also includes the two inverse identifier maps; accept those on load.
    protected fun saveAlignedVectors(
        fileName: String,
        extra: (ObjectOutputStream) -> Unit = {},
    ) {
        ObjectOutputStream(FileOutputStream(fileName)).use { output ->
            output.writeObject(entityVec)
            output.writeObject(relationVec)
            output.writeObject(id2entity)
            output.writeObject(id2relation)
            extra(output)
        }
    }

    @Suppress("UNCHECKED_CAST")
    protected fun loadAlignedVectors(
        fileName: String,
        extra: (Any?, ObjectInputStream, Array<DoubleArray>, Array<DoubleArray>) -> Unit = { marker, _, _, _ ->
            if (marker != null) throw IOException("Unexpected model data: $marker")
        },
    ) {
        ObjectInputStream(FileInputStream(fileName)).use { input ->
            fun vectors(label: String): Array<DoubleArray> {
                val rows = input.readObject() as? Array<DoubleArray?> ?: throw IOException("Invalid $label vectors")
                if (rows.any { it == null || it.any { value -> !value.isFinite() } }) throw IOException("Invalid $label vectors")
                val width = rows.firstOrNull()?.size
                if (rows.any { it!!.size != width }) throw IOException("Invalid $label dimensions")
                return rows as Array<DoubleArray>
            }

            fun identifiers(count: Int): MutableMap<Int, String> {
                val map = input.readObject() as? Map<*, *> ?: throw IOException("Invalid identifiers")
                if (map.size != count || map.keys.any { it !is Int || it !in 0 until count } || map.values.any { it !is String } ||
                    map.values.toSet().size != count
                ) {
                    throw IOException("Invalid identifiers")
                }
                return (map as Map<Int, String>).toMutableMap()
            }

            fun next(): Any? =
                try {
                    input.readObject()
                } catch (_: EOFException) {
                    null
                }
            val e = vectors("entity")
            val r = vectors("relation")
            val eIds = identifiers(e.size)
            val rIds = identifiers(r.size)
            var marker = next()
            if (marker is Map<*, *>) {
                if (next() !is Map<*, *>) throw IOException("Invalid legacy identifier maps")
                marker = next()
            }
            extra(marker, input, e, r)
            entityVec = e
            relationVec = r
            id2entity = eIds
            id2relation = rIds
            entity2id = eIds.entries.associate { it.value to it.key }.toMutableMap()
            relation2id = rIds.entries.associate { it.value to it.key }.toMutableMap()
            restoreGraphMetadata()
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
