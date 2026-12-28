package com.fujitsu.labs.transe

import mu.KotlinLogging
import java.io.IOException
import java.util.Properties
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * TransH: Knowledge Graph Embedding by Translating on Hyperplanes (Wang et al., AAAI 2014).
 * https://doi.org/10.1609/aaai.v28i1.8870
 */
open class TransH : Embedding {
    private val logger = KotlinLogging.logger {}
    protected open val vectorFormat = "TransH:1"
    protected var useL1Distance = false
        private set
    private var trainingEntities: Array<DoubleArray> = emptyArray()
    private var explicitBatchSize: Int? = null
    private var normals: Array<DoubleArray> = emptyArray()
    private var constraintWeight = 0.25
    private var orthogonalityTolerance = 0.01

    constructor(fileName: String) : super(fileName) {
        val properties = Properties()
        java.io
            .File(fileName)
            .inputStream()
            .use { properties.load(it) }
        loadParameters(properties)
    }

    constructor() : super() {
        val properties = Properties()
        ClassLoader.getSystemResourceAsStream("params.properties").use { properties.load(it) }
        loadParameters(properties)
    }

    private fun loadParameters(properties: Properties) {
        constraintWeight = properties.getProperty("transh.constraintWeight", "0.25").toDouble()
        orthogonalityTolerance = properties.getProperty("transh.epsilon", "0.01").toDouble()
        explicitBatchSize = properties.getProperty("transh.batchSize")?.toInt()
        require(explicitBatchSize?.let { it > 0 } ?: true)
        require(n >= 2 && nbatches > 0 && nepoch >= 0)
        require(rate.isFinite() && rate > 0 && margin.isFinite() && margin >= 0)
        require(constraintWeight.isFinite() && constraintWeight >= 0)
        require(orthogonalityTolerance in 0.0..1.0)
    }

    override fun prepare(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): TransH {
        prepareGraph(entities.distinct(), relations.distinct(), triples.distinct())
        entityVec = emptyArray()
        relationVec = emptyArray()
        normals = emptyArray()
        trainingEntities = emptyArray()
        return this
    }

    override fun run() {
        adam?.reset()
        val bound = 6.0 / sqrt(n.toDouble())

        fun randomVector() = DoubleArray(n) { rand(-bound, bound) }
        entityVec = initializeRows(entityNum) { randomVector().also { norm(it) } }
        normals = initializeRows(relationNum) { randomVector().also { normalizeNormal(it) } }
        relationVec = initializeRows(relationNum) { randomVector() }
        trainingEntities = initializeTrainingEntities()
        for (r in relationVec.indices) {
            val translation = relationVec[r]
            val normal = normals[r]
            val projection = dot(translation, normal)
            for (i in translation.indices) translation[i] -= projection * normal[i]
            norm(translation)
        }
        useL1Distance = false
        res = 0.0
        val order = fbH.indices.toMutableList()
        val sampler = batchSampler()
        val random = java.util.SplittableRandom()
        if (order.isEmpty()) return
        val batches = minOf(nbatches, order.size)
        val batchSize = explicitBatchSize ?: (order.size / batches)
        val remainder = if (explicitBatchSize == null) order.size % batches else 0
        repeat(nepoch) { epoch ->
            res = 0.0
            for (i in order.lastIndex downTo 1) {
                val j = random.nextInt(i + 1)
                val value = order[i]
                order[i] = order[j]
                order[j] = value
            }
            var start = 0
            var batch = 0
            while (start < order.size) {
                val end = start + minOf(order.size - start, batchSize + if (batch < remainder) 1 else 0)
                val pairs = sampler.sampleBatch(order, start, end, threads, random, ::TrainingPair)
                updateBatch(pairs)
                start = end
                batch++
            }
            logger.info("epoch:$epoch $res")
        }
    }

    protected open fun initializeTrainingEntities(): Array<DoubleArray> = entityVec

    internal data class TrainingPair(
        val head: Int,
        val tail: Int,
        val relation: Int,
        val negativeHead: Int,
        val negativeTail: Int,
    )

    internal fun updateBatch(pairs: List<TrainingPair>) {
        val gradients =
            parallelGradients(pairs, threads) { (h, t, r, nh, nt), local ->
                val head = trainingEntities[h]
                val tail = trainingEntities[t]
                val negativeHead = trainingEntities[nh]
                val negativeTail = trainingEntities[nt]
                val translation = relationVec[r]
                val normal = normals[r]
                val positive = residual(head, tail, translation, normal)
                val negative = residual(negativeHead, negativeTail, translation, normal)
                val loss = margin + dot(positive, positive) - dot(negative, negative)
                if (loss <= 0.0) return@parallelGradients
                local.loss += loss
                accumulateScoreGradient(
                    head,
                    tail,
                    normal,
                    positive,
                    1.0,
                    local.gradient(head),
                    local.gradient(tail),
                    local.gradient(translation),
                    local.gradient(normal),
                )
                accumulateScoreGradient(
                    negativeHead,
                    negativeTail,
                    normal,
                    negative,
                    -1.0,
                    local.gradient(negativeHead),
                    local.gradient(negativeTail),
                    local.gradient(translation),
                    local.gradient(normal),
                )
            }

        // Equation (4): include every entity and relation in the soft constraints.
        if (constraintWeight > 0.0) {
            for (entity in trainingEntities) {
                val violation = dot(entity, entity) - 1.0
                if (violation > 0.0) {
                    gradients.loss += constraintWeight * violation
                    val entityGradient = gradients.gradient(entity)
                    for (i in entity.indices) entityGradient[i] += 2.0 * constraintWeight * entity[i]
                }
            }
            for (r in relationVec.indices) {
                val translation = relationVec[r]
                val normal = normals[r]
                gradients.loss += constraintWeight *
                    accumulateOrthogonalityGradient(
                        translation,
                        normal,
                        orthogonalityTolerance,
                        constraintWeight,
                        gradients.gradient(translation),
                        gradients.gradient(normal),
                    )
            }
        }
        updateGradients(gradients)
        parallelRows(normals.size, threads) { normalizeNormal(normals[it]) }
    }

    private fun normalizeNormal(normal: DoubleArray) {
        val length = vecLen(normal)
        if (length == 0.0) {
            normal[0] = 1.0
        } else {
            for (i in normal.indices) normal[i] /= length
        }
    }

    private fun score(
        head: Int,
        tail: Int,
        relation: Int,
    ): Double {
        val h = entityVec[head]
        val t = entityVec[tail]
        val translation = relationVec[relation]
        val normal = normals[relation]
        var projection = 0.0
        for (i in h.indices) projection += (h[i] - t[i]) * normal[i]
        var result = 0.0
        for (i in h.indices) {
            val value = h[i] - t[i] - projection * normal[i] + translation[i]
            result += if (useL1Distance) abs(value) else value * value
        }
        return result
    }

    override fun predictTail0(
        head: String,
        relation: String,
    ) = tailScores(head, relation).ranked()

    internal override fun tailScores(
        head: String,
        relation: String,
        parallelism: Int,
    ): CandidateScores {
        val h = entity2id[head] ?: return CandidateScores.fromMap(emptyMap())
        val r = relation2id[relation] ?: return CandidateScores.fromMap(emptyMap())
        return candidateScores(true, entityVec[h].size, parallelism = parallelism) { score(h, it, r) }
    }

    internal override fun restrictedTailScores(
        head: String,
        relation: String,
        candidates: Set<String>,
        parallelism: Int,
    ): CandidateScores {
        val h = entity2id.getValue(head)
        val r = relation2id.getValue(relation)
        val names = candidates.toList()
        return scoreCandidates(IntArray(names.size) { entity2id.getValue(names[it]) }, names, parallelism, entityVec[h].size) {
            score(h, it, r)
        }
    }

    override fun predictHead0(
        relation: String,
        tail: String,
    ) = headScores(relation, tail).ranked()

    internal override fun headScores(
        relation: String,
        tail: String,
        parallelism: Int,
    ): CandidateScores {
        val r = relation2id[relation] ?: return CandidateScores.fromMap(emptyMap())
        val t = entity2id[tail] ?: return CandidateScores.fromMap(emptyMap())
        return candidateScores(true, entityVec[t].size, parallelism = parallelism) { score(it, t, r) }
    }

    override fun predictRelation0(
        head: String,
        tail: String,
    ) = relationScores(head, tail).ranked()

    internal override fun relationScores(
        head: String,
        tail: String,
        parallelism: Int,
    ): CandidateScores {
        val h = entity2id[head] ?: return CandidateScores.fromMap(emptyMap())
        val t = entity2id[tail] ?: return CandidateScores.fromMap(emptyMap())
        val difference = arraySub(entityVec[h], entityVec[t])
        return candidateScores(false, difference.size, parallelism = parallelism) { r ->
            val normal = normals[r]
            val translation = relationVec[r]
            var projection = 0.0
            for (i in difference.indices) projection += difference[i] * normal[i]
            var result = 0.0
            for (i in difference.indices) {
                val value = difference[i] - projection * normal[i] + translation[i]
                result += if (useL1Distance) abs(value) else value * value
            }
            result
        }
    }

    override fun classify(
        head: String,
        relation: String,
        tail: String,
        score: Double,
    ): Boolean {
        val h = entity2id[head] ?: return false
        val r = relation2id[relation] ?: return false
        val t = entity2id[tail] ?: return false
        return score(h, t, r) < score
    }

    override fun saveVectors(fileName: String) =
        saveAlignedVectors(fileName) { output ->
            output.writeObject(vectorFormat)
            output.writeObject(normals)
        }

    @Suppress("UNCHECKED_CAST")
    override fun loadVectors(fileName: String) =
        loadAlignedVectors(fileName) { marker, input, entities, relations ->
            val data = if (marker == vectorFormat) input.readObject() else marker
            val loaded = data as? Array<DoubleArray?> ?: throw IOException("Invalid TransH normals")
            val dimension = entities.firstOrNull()?.size ?: relations.firstOrNull()?.size ?: n
            if (dimension < 2 || (entities.asSequence() + relations.asSequence()).any { it.size != dimension } ||
                loaded.size != relations.size ||
                loaded.any { it == null || it.size != dimension || it.any { v -> !v.isFinite() } || abs(vecLen(it) - 1.0) > 1e-6 }
            ) {
                throw IOException("Invalid TransH vector dimensions or hyperplane normals")
            }
            normals = loaded as Array<DoubleArray>
            trainingEntities = emptyArray()
            useL1Distance = false
        }

    companion object {
        private fun dot(
            a: DoubleArray,
            b: DoubleArray,
        ): Double = a.indices.sumOf { a[it] * b[it] }

        internal fun residual(
            head: DoubleArray,
            tail: DoubleArray,
            translation: DoubleArray,
            normal: DoubleArray,
        ): DoubleArray {
            val difference = DoubleArray(head.size) { head[it] - tail[it] }
            val projection = dot(difference, normal)
            return DoubleArray(head.size) { difference[it] - projection * normal[it] + translation[it] }
        }

        // Differentiate ||(I - ww^T)(h - t) + d||^2 with respect to every parameter.
        internal fun accumulateScoreGradient(
            head: DoubleArray,
            tail: DoubleArray,
            normal: DoubleArray,
            residual: DoubleArray,
            sign: Double,
            headGradient: DoubleArray,
            tailGradient: DoubleArray,
            translationGradient: DoubleArray,
            normalGradient: DoubleArray,
        ) {
            val projection = head.indices.sumOf { (head[it] - tail[it]) * normal[it] }
            val residualProjection = dot(residual, normal)
            for (i in head.indices) {
                val entityGradient = 2.0 * sign * (residual[i] - residualProjection * normal[i])
                headGradient[i] += entityGradient
                tailGradient[i] -= entityGradient
                translationGradient[i] += 2.0 * sign * residual[i]
                normalGradient[i] -= 2.0 * sign * (projection * residual[i] + residualProjection * (head[i] - tail[i]))
            }
        }

        // Gradient of the active squared cosine penalty in equation (4).
        internal fun accumulateOrthogonalityGradient(
            translation: DoubleArray,
            normal: DoubleArray,
            epsilon: Double,
            weight: Double,
            translationGradient: DoubleArray,
            normalGradient: DoubleArray,
        ): Double {
            val squaredLength = dot(translation, translation)
            if (squaredLength == 0.0) return 0.0
            val projection = dot(translation, normal)
            val cosineSquared = projection * projection / squaredLength
            val violation = cosineSquared - epsilon * epsilon
            if (violation <= 0.0) return 0.0
            val factor = 2.0 * weight * projection / squaredLength
            for (i in translation.indices) {
                translationGradient[i] += factor * normal[i] - 2.0 * weight * cosineSquared * translation[i] / squaredLength
                normalGradient[i] += factor * translation[i]
            }
            return violation
        }
    }
}
