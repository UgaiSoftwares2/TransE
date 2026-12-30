package com.fujitsu.labs.transe

import mu.KotlinLogging
import java.io.FileInputStream
import java.io.IOException
import java.util.BitSet
import java.util.Properties
import kotlin.math.abs
import kotlin.math.sign
import kotlin.math.sqrt

/**
 * TransRを用いた学習、予測を行うクラス.
 * @author ugai@fujitsu.com
 */
open class TransR : Embedding {
    private val logger = KotlinLogging.logger {}

    private var trainingEntities: Array<DoubleArray> = arrayOf()
    private var a: Array<Array<DoubleArray>> = arrayOf()
    private var m: Int = 0
    private val pretrainingProperties: Properties
    private var pretrainEpochs = 0
    private var batchSize: Int? = null
    protected val relationDimension: Int get() = m

    constructor(fileName: String) : this(Properties().apply { FileInputStream(fileName).use { load(it) } })

    constructor() : this(Properties().apply { ClassLoader.getSystemResourceAsStream("params.properties").use { load(it) } })

    private constructor(properties: Properties) : super(properties) {
        pretrainingProperties = properties
        loadParameters(properties)
    }

    private fun loadParameters(properties: Properties) {
        m = properties.getProperty("transr.relationDimension", n.toString()).toInt()
        pretrainEpochs = properties.getProperty("transr.pretrainEpochs", nepoch.toString()).toInt()
        batchSize = properties.getProperty("transr.batchSize")?.toInt()
        require(n > 0 && m > 0) { "Embedding dimensions must be positive" }
        require(nepoch >= 0 && pretrainEpochs >= 0) { "Epoch counts must be non-negative" }
        require(nbatches > 0 && (batchSize == null || batchSize!! > 0)) { "Batch count and size must be positive" }
        require(rate.isFinite() && rate > 0 && margin.isFinite() && margin >= 0) { "Invalid learning rate or margin" }
    }

    protected open val vectorFormat: String = "TransR:1"

    override fun saveVectors(fileName: String) =
        saveAlignedVectors(fileName) { output ->
            output.writeObject(vectorFormat)
            output.writeObject(a)
        }

    @Suppress("UNCHECKED_CAST")
    override fun loadVectors(fileName: String) =
        loadAlignedVectors(fileName) { marker, input, entities, relations ->
            if (marker == null) throw IOException("TransR projection matrices are missing")
            val data = if (marker == vectorFormat) input.readObject() else marker
            val matrices = data as? Array<Array<DoubleArray?>?> ?: throw IOException("Invalid TransR projection matrices")
            val entityDimension = entities.firstOrNull()?.size ?: n
            val relationDimension = relations.firstOrNull()?.size ?: m
            if (matrices.size != relations.size ||
                matrices.any { matrix ->
                    matrix == null || matrix.size != entityDimension ||
                        matrix.any { row -> row == null || row.size != relationDimension || row.any { !it.isFinite() } }
                }
            ) {
                throw IOException("TransR projection matrix dimensions do not match the saved vectors")
            }
            a = matrices as Array<Array<DoubleArray>>
            m = relationDimension
            trainingEntities = emptyArray()
        }

    override fun predictTail0(
        head: String,
        relation: String,
    ): Map<String, Double> = tailScores(head, relation).ranked()

    internal override fun tailScores(
        head: String,
        relation: String,
        parallelism: Int,
    ): CandidateScores {
        val r = relation2id.getValue(relation)
        val query = arrayAdd(project(entity2id.getValue(head), r), relationVec[r])
        return candidateScoresWithWorker(true, n * m, parallelism = parallelism) { projectedScorer(query, r) }
    }

    /**
     * ヘッドとテールからリレーションを予測するメソッド.
     */
    override fun predictRelation0(
        head: String,
        tail: String,
    ): Map<String, Double> = relationScores(head, tail).ranked()

    internal override fun relationScores(
        head: String,
        tail: String,
        parallelism: Int,
    ): CandidateScores {
        val difference = arraySub(entityVec[entity2id.getValue(tail)], entityVec[entity2id.getValue(head)])
        return candidateScoresWithWorker(false, n * m, parallelism = parallelism) {
            val projected = DoubleArray(m)
            val scorer: (Int) -> Double = { r ->
                projectInto(difference, a[r], projected)
                vectorDistance(projected, relationVec[r], squaredL2 = true)
            }
            scorer
        }
    }

    /**
     * リレーションとテールからヘッドを予測するメソッド.
     */
    internal override fun restrictedTailScores(
        head: String,
        relation: String,
        candidates: Set<String>,
        parallelism: Int,
    ): CandidateScores {
        val r = relation2id.getValue(relation)
        val query = arrayAdd(project(entity2id.getValue(head), r), relationVec[r])
        val names = candidates.toList()
        return scoreCandidatesWithWorker(
            IntArray(names.size) {
                entity2id.getValue(names[it])
            },
            names,
            parallelism,
            n * m,
        ) { projectedScorer(query, r) }
    }

    override fun predictHead0(
        relation: String,
        tail: String,
    ): Map<String, Double> = headScores(relation, tail).ranked()

    internal override fun headScores(
        relation: String,
        tail: String,
        parallelism: Int,
    ): CandidateScores {
        val r = relation2id.getValue(relation)
        val query = arraySub(project(entity2id.getValue(tail), r), relationVec[r])
        return candidateScoresWithWorker(true, n * m, parallelism = parallelism) { projectedScorer(query, r) }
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
        val r = relation2id.getValue(relation)
        val query = arrayAdd(project(entity2id.getValue(head), r), relationVec[r])
        return projectedScorer(query, r)(entity2id.getValue(tail)) < score
    }

    fun getRelationMatrixMap(): Map<String, org.nd4j.linalg.api.ndarray.INDArray> =
        id2relation.entries.associate { (id, name) ->
            name to
                org.nd4j.linalg.factory.Nd4j
                    .create(a[id])
        }

    private fun projectInto(
        vector: DoubleArray,
        matrix: Array<DoubleArray>,
        projected: DoubleArray,
    ) {
        projected.fill(0.0)
        for (row in vector.indices) {
            val value = vector[row]
            val weights = matrix[row]
            for (column in projected.indices) projected[column] += value * weights[column]
        }
    }

    private fun project(
        entity: Int,
        relation: Int,
    ): DoubleArray = DoubleArray(relationVec[relation].size).also { projectInto(entityVec[entity], a[relation], it) }

    private fun projectedScorer(
        query: DoubleArray,
        relation: Int,
    ): (Int) -> Double {
        val matrix = a[relation]
        val projected = DoubleArray(query.size)
        return { entity ->
            projectInto(entityVec[entity], matrix, projected)
            vectorDistance(query, projected, squaredL2 = true)
        }
    }

    /** A table scoped to a single evaluation of queries using this relation. */
    internal fun projectedEntitiesForEvaluation(
        relation: String,
        parallelism: Int,
    ): Array<DoubleArray> {
        val r = relation2id.getValue(relation)
        val projected = Array(entityVec.size) { DoubleArray(relationVec[r].size) }
        parallelRows(projected.size, parallelism) { projectInto(entityVec[it], a[r], projected[it]) }
        return projected
    }

    internal fun scoresFromProjectedEntities(
        entity: String,
        relation: String,
        predictHead: Boolean,
        projected: Array<DoubleArray>,
        candidates: Set<String>?,
        parallelism: Int,
    ): CandidateScores {
        val r = relation2id.getValue(relation)
        val fixed = projected[entity2id.getValue(entity)]
        val query = if (predictHead) arraySub(fixed, relationVec[r]) else arrayAdd(fixed, relationVec[r])
        if (candidates == null) {
            return candidateScores(true, query.size, parallelism = parallelism) {
                vectorDistance(query, projected[it], squaredL2 = true)
            }
        }
        val names = candidates.toList()
        val ids = IntArray(names.size) { entity2id.getValue(names[it]) }
        return scoreCandidates(ids, names, parallelism, query.size) { vectorDistance(query, projected[it], squaredL2 = true) }
    }

    override fun prepare(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): TransR {
        prepareGraph(entities, relations, triples)
        return this
    }

    private fun residual(
        head: Int,
        tail: Int,
        relation: Int,
    ): DoubleArray {
        val values = relationVec[relation].copyOf()
        val matrix = a[relation]
        for (row in 0 until n) {
            val difference = trainingEntities[head][row] - trainingEntities[tail][row]
            for (column in 0 until m) values[column] += difference * matrix[row][column]
        }
        return values
    }

    private fun distance(residual: DoubleArray): Double = residual.sumOf { if (l1Flag) abs(it) else it * it }

    protected open fun initializeTrainingEntities(): Array<DoubleArray> = entityVec

    protected open fun samplesPerEpoch(): Int = fbH.size

    override fun run() {
        adam?.reset()
        initializeFromTransE()
        a = Array(relationNum) { Array(n) { row -> DoubleArray(m) { column -> if (row == column) 1.0 else 0.0 } } }
        trainingEntities = initializeTrainingEntities()
        trainingEntities.forEach { norm(it) }
        relationVec.forEach { norm(it) }
        train()
    }

    private fun initializeFromTransE() {
        val model = TransE(pretrainingProperties)
        model.copyPreparedGraphFrom(this)
        model.pretrain(pretrainEpochs)
        entityVec = model.entityVec
        // The rectangular identity maps the common coordinates. Nonzero initial values let extra relation axes learn.
        val bound = 1.0 / sqrt(m.toDouble())
        relationVec =
            model
                .copyRelationVectors()
                .map { pretrained ->
                    DoubleArray(m) { i -> if (i < pretrained.size) pretrained[i] else rand(-bound, bound) }
                }.toTypedArray()
    }

    internal data class TrainingPair(
        val head: Int,
        val tail: Int,
        val relation: Int,
        val negativeHead: Int,
        val negativeTail: Int,
    )

    private fun train() {
        val samples = samplesPerEpoch()
        val order = (0 until samples).toMutableList()
        val sampler = batchSampler()
        val random = java.util.SplittableRandom()
        val seenEndpoints = Array(relationNum) { BitSet(trainingEntities.size) }
        for (i in fbH.indices) {
            seenEndpoints[fbR[i]].set(fbH[i])
            seenEndpoints[fbR[i]].set(fbL[i])
        }
        logger.info("samples per epoch: $samples")
        for (epoch in 0 until nepoch) {
            res = 0.0
            order.shuffle()
            var start = 0
            var batch = 0
            while (start < samples) {
                val count = minOf(batchSize ?: samplesInBatch(batch), samples - start)
                val end = start + count
                val pairs = sampler.sampleBatch(order, start, end, threads, random, ::TrainingPair)
                val endpoints = mutableMapOf<Int, BitSet>()
                for ((head, tail, relation, negativeHead, negativeTail) in pairs) {
                    val ids = endpoints.getOrPut(relation) { BitSet(trainingEntities.size) }
                    ids.set(head)
                    ids.set(tail)
                    ids.set(negativeHead)
                    ids.set(negativeTail)
                }
                updateBatch(pairs)
                for ((relation, ids) in endpoints) seenEndpoints[relation].or(ids)
                enforceConstraints(endpoints)
                start = end
                batch++
            }
            logger.info("epoch:$epoch $res")
        }
        // A later update can change a shared entity or its projection. Recheck every observed positive and negative endpoint.
        // Scaling an entity down cannot violate a constraint already checked with another fixed matrix.
        enforceConstraints(seenEndpoints.indices.associateWith { seenEndpoints[it] })
    }

    internal fun updateBatch(pairs: List<TrainingPair>) {
        val gradients =
            parallelGradients(pairs, threads) { (head, tail, relation, negativeHead, negativeTail), local ->
                val positive = residual(head, tail, relation)
                val negative = residual(negativeHead, negativeTail, relation)
                val loss = margin + distance(positive) - distance(negative)
                check(loss.isFinite()) { "Non-finite TransR training loss" }
                if (loss <= 0.0) return@parallelGradients
                local.loss += loss
                val p = DoubleArray(m) { if (l1Flag) sign(positive[it]) else 2 * positive[it] }
                val q = DoubleArray(m) { if (l1Flag) sign(negative[it]) else 2 * negative[it] }
                val matrix = a[relation]

                val headVector = trainingEntities[head]
                val tailVector = trainingEntities[tail]
                val negativeHeadVector = trainingEntities[negativeHead]
                val negativeTailVector = trainingEntities[negativeTail]
                val headGradient = local.gradient(headVector)
                val tailGradient = local.gradient(tailVector)
                val negativeHeadGradient = local.gradient(negativeHeadVector)
                val negativeTailGradient = local.gradient(negativeTailVector)
                val relationGradient = local.gradient(relationVec[relation])
                for (row in 0 until n) {
                    val matrixGradient = local.gradient(matrix[row])
                    val difference = headVector[row] - tailVector[row]
                    val negativeDifference = negativeHeadVector[row] - negativeTailVector[row]
                    var entityGradient = 0.0
                    var negativeEntityGradient = 0.0
                    for (column in 0 until m) {
                        entityGradient += matrix[row][column] * p[column]
                        negativeEntityGradient += matrix[row][column] * q[column]
                        matrixGradient[column] += difference * p[column] - negativeDifference * q[column]
                    }
                    headGradient[row] += entityGradient
                    tailGradient[row] -= entityGradient
                    negativeHeadGradient[row] -= negativeEntityGradient
                    negativeTailGradient[row] += negativeEntityGradient
                }
                for (column in 0 until m) relationGradient[column] += p[column] - q[column]
            }
        updateGradients(gradients)
    }

    internal fun enforceConstraints(endpoints: Map<Int, BitSet>) {
        // Multiple entity IDs can refer to the same parameter row. Group by array identity
        // so each worker exclusively owns every row it changes.
        val relationsByVector = LinkedHashMap<DoubleArray, MutableList<Int>>()
        for ((relation, ids) in endpoints) {
            norm(relationVec[relation])
            var entity = ids.nextSetBit(0)
            while (entity >= 0) {
                val relations = relationsByVector.getOrPut(trainingEntities[entity]) { mutableListOf() }
                if (relations.lastOrNull() != relation) relations.add(relation)
                entity = ids.nextSetBit(entity + 1)
            }
        }
        val rows = relationsByVector.entries.toList()
        parallelRowRanges(rows.size, threads) { start, end ->
            // The scratch vector is private to this worker and reused across all projections.
            val projected = DoubleArray(m)
            for (index in start until end) {
                val (vector, relations) = rows[index]
                norm(vector)
                var maxSquaredLength = 1.0
                for (relation in relations) {
                    val matrix = a[relation]
                    projected.fill(0.0)
                    for (row in vector.indices) {
                        val value = vector[row]
                        val weights = matrix[row]
                        for (column in projected.indices) projected[column] += value * weights[column]
                    }
                    var squaredLength = 0.0
                    for (value in projected) squaredLength += value * value
                    check(squaredLength.isFinite()) { "Non-finite TransR projection" }
                    maxSquaredLength = maxOf(maxSquaredLength, squaredLength)
                }
                // Each relation constraint only reduces the length of the same vector.
                // Their composition is equivalent to a single scaling by the strictest bound.
                if (maxSquaredLength > 1.0) {
                    val length = sqrt(maxSquaredLength)
                    for (i in vector.indices) vector[i] /= length
                }
            }
        }
    }
}
