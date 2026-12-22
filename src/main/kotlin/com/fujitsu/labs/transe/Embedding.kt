package com.fujitsu.labs.transe

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import mu.KotlinLogging
import org.nd4j.linalg.api.buffer.DataType
import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.linalg.ops.transforms.Transforms
import java.io.EOFException
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStream
import java.io.ObjectInputStream
import java.io.ObjectOutputStream
import java.util.Properties
import java.util.SplittableRandom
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
    protected val transRBatchSize: Int
    protected val transRPrecision: DataType
    protected val transEBatchSize: Int
    protected val transEPrecision: DataType
    protected val transHBatchSize: Int
    protected val transHPrecision: DataType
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

    protected open fun getEntityNdMap(): Map<String, INDArray> {
        if (entityNdMap0.isEmpty()) {
            entityNdMap0 = id2entity.asIterable().associate { it.value to Nd4j.create(arrayOf(entityVec[it.key])) }.toMap()
        }
        return entityNdMap0
    }

    protected open fun getRelationNdMap(): Map<String, INDArray> {
        if (relationNdMap0.isEmpty()) {
            relationNdMap0 = id2relation.asIterable().associate { it.value to Nd4j.create(arrayOf(relationVec[it.key])) }.toMap()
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

    private constructor(stream: InputStream) : this(Properties().apply { stream.use { load(it) } })

    protected constructor(property: Properties) {
        logger.debug(property.toString())
        rate = property.getProperty("rate").toDouble()
        method = property.getProperty("method").toInt()
        margin = property.getProperty("margin").toDouble()
        n = property.getProperty("n").toInt()
        l1Flag = property.getProperty("l1Flag").toBoolean()
        nbatches = property.getProperty("nbatches").toInt()
        nepoch = property.getProperty("nepoch").toInt()
        transRBatchSize = property.getProperty("transr.batchSize", "128").toInt()
        require(transRBatchSize >= 0) { "transr.batchSize must be non-negative" }
        transRPrecision = when (property.getProperty("transr.precision", "float64").trim().lowercase()) {
            "float32" -> DataType.FLOAT
            "float64" -> DataType.DOUBLE
            else -> throw IllegalArgumentException("transr.precision must be float32 or float64")
        }
        transEBatchSize = property.getProperty("transe.batchSize", "256").toInt()
        require(transEBatchSize >= 0) { "transe.batchSize must be non-negative" }
        transEPrecision = when (property.getProperty("transe.precision", "float64").trim().lowercase()) {
            "float32" -> DataType.FLOAT
            "float64" -> DataType.DOUBLE
            else -> throw IllegalArgumentException("transe.precision must be float32 or float64")
        }
        transHBatchSize = property.getProperty("transh.batchSize", "1024").toInt()
        require(transHBatchSize >= 0) { "transh.batchSize must be non-negative" }
        transHPrecision = when (property.getProperty("transh.precision", "float64").trim().lowercase()) {
            "float32" -> DataType.FLOAT
            "float64" -> DataType.DOUBLE
            else -> throw IllegalArgumentException("transh.precision must be float32 or float64")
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
    open fun getNeighbours(
        node: String,
        score: Double,
    ): Map<String, Double> {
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
     * @param minScore コサイン類似度がminScoreより大きい場合に出力
     */
    open fun predictTail(
        head: String,
        relation: String,
        minScore: Double,
    ): Map<String, Double> =
        predictTail0(head, relation).filter {
            it.value < minScore
        }

    /**
     * ヘッドとテールからリレーションを予測するメソッド.
     * @param minScore コサイン類似度がminScoreより大きい場合に出力
     */
    protected open fun predictRelation(
        head: String,
        tail: String,
        minScore: Double,
    ): Map<String, Double> =
        predictRelation0(head, tail).filter {
            it.value < minScore
        }

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     * @param minScore コサイン類似度がminScoreより大きい場合に出力
     */
    private fun predictHead(
        relation: String,
        tail: String,
        minScore: Double,
    ): Map<String, Double> =
        predictHead0(relation, tail).filter {
            it.value < minScore
        }

    protected fun rand(
        min: Double,
        max: Double,
    ): Double = min + (max - min) * ThreadLocalRandom.current().nextDouble()

    protected fun normal(
        x: Double,
        miu: Double,
        sigma: Double,
    ): Double {
        return 1.0 / Math.sqrt(2.0 * Math.PI) / sigma * Math.exp(-1.0 * (x - miu) * (x - miu) / (2.0 * sigma * sigma))
    }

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
            for (ii in a.indices)
                a[ii] /= x
        }
    }

    internal fun samplesInBatch(batch: Int): Int = fbH.size / nbatches + if (batch < fbH.size % nbatches) 1 else 0

    protected fun randMax(x: Int): Int = (srandom.nextDouble() * x).toInt()

    @JvmOverloads
    protected fun negativeEntity(
        head: Int,
        tail: Int,
        relation: Int,
        corruptTail: Boolean,
        candidateCount: Int = entityNum,
    ): Int? {
        if (candidateCount == 0) return null

        fun isNegative(candidate: Int): Boolean =
            if (corruptTail) Triple(head, relation, candidate) !in ok else Triple(candidate, relation, tail) !in ok

        repeat(minOf(candidateCount, 32)) {
            val candidate = srandom.nextInt(candidateCount)
            if (isNegative(candidate)) return candidate
        }
        // Reservoir sampling gives every remaining valid candidate equal probability.
        var selected: Int? = null
        var count = 0
        for (candidate in 0 until candidateCount) {
            if (isNegative(candidate)) {
                count++
                if (srandom.nextInt(count) == 0) selected = candidate
            }
        }
        return selected
    }

    internal fun sampleNegative(
        head: Int,
        tail: Int,
        relation: Int,
        corruptTail: Boolean,
        candidateCount: Int = entityNum,
    ): Pair<Int, Boolean>? {
        negativeEntity(head, tail, relation, corruptTail, candidateCount)?.let { return it to corruptTail }
        return negativeEntity(head, tail, relation, !corruptTail, candidateCount)?.let { it to !corruptTail }
    }

    protected open fun clearPredictionCaches() {
        entityNdMap0 = emptyMap()
        relationNdMap0 = emptyMap()
    }

    protected fun resetTrainingData() {
        id2entity.clear()
        id2relation.clear()
        entity2id.clear()
        relation2id.clear()
        entity2num.clear()
        ok.clear()
        fbH.clear()
        fbL.clear()
        fbR.clear()
        clearPredictionCaches()
    }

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
    fun saveVectors(fileName: String) {
        ObjectOutputStream(FileOutputStream(fileName)).use { output ->
            output.writeObject(entityVec)
            output.writeObject(relationVec)
            output.writeObject(id2entity)
            output.writeObject(id2relation)
            writeModelData(output)
        }
    }

    protected open fun writeModelData(output: ObjectOutputStream) {
        // The original vector-only format requires no additional data.
    }

    protected open fun validateLoadedVectors(
        entities: Array<DoubleArray>,
        relations: Array<DoubleArray>,
        entityIds: Map<Int, String>,
        relationIds: Map<Int, String>,
    ) {
        // Vector-only models do not require shared rows.
    }

    protected open fun readModelData(
        input: ObjectInputStream,
        entities: Array<DoubleArray>,
        relations: Array<DoubleArray>,
    ) {
        try {
            val format = input.readObject()
            throw IOException("Unexpected model data: $format")
        } catch (_: EOFException) {
            // Existing vector-only files end after the identifier maps.
        }
    }

    @Suppress("UNCHECKED_CAST")
    private fun readVectors(
        input: ObjectInputStream,
        label: String,
    ): Array<DoubleArray> {
        val vectors =
            input.readObject() as? Array<DoubleArray?>
                ?: throw IOException("Invalid $label vectors")
        if (vectors.any { it == null }) {
            throw IOException("Invalid $label vectors: null row")
        }
        return vectors as Array<DoubleArray>
    }

    private fun readIdentifiers(
        input: ObjectInputStream,
        vectorCount: Int,
        label: String,
    ): MutableMap<Int, String> {
        val ids =
            input.readObject() as? Map<*, *>
                ?: throw IOException("Invalid $label identifiers")
        if (ids.size != vectorCount) {
            throw IOException("Invalid $label identifier count")
        }
        val validated = mutableMapOf<Int, String>()
        for ((id, name) in ids) {
            if (id !is Int || id !in 0 until vectorCount || name !is String) {
                throw IOException("Invalid $label identifier")
            }
            validated[id] = name
        }
        if (validated.values.toSet().size != vectorCount) {
            throw IOException("Duplicate $label identifier names")
        }
        return validated
    }

    /**
     * 学習済みベクトルを読み込む.
     */
    fun loadVectors(fileName: String) {
        ObjectInputStream(FileInputStream(fileName)).use { input ->
            val entities = readVectors(input, "entity")
            val relations = readVectors(input, "relation")
            val entityIds = readIdentifiers(input, entities.size, "entity")
            val relationIds = readIdentifiers(input, relations.size, "relation")
            val entityNames = entityIds.entries.associate { it.value to it.key }
            val relationNames = relationIds.entries.associate { it.value to it.key }
            validateLoadedVectors(entities, relations, entityIds, relationIds)
            readModelData(input, entities, relations)

            entityVec = entities
            relationVec = relations
            id2entity = entityIds
            id2relation = relationIds
            entity2id.clear()
            entity2id.putAll(entityNames)
            relation2id.clear()
            relation2id.putAll(relationNames)
            entityNum = entityVec.size
            relationNum = relationVec.size
            clearPredictionCaches()
        }
    }
}
