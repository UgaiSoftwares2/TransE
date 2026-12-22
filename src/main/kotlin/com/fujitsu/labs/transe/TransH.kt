package com.fujitsu.labs.transe

import mu.KotlinLogging
import java.io.EOFException
import java.io.IOException
import java.io.ObjectInputStream
import java.io.ObjectOutputStream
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
    private var headCorruptionProbability = DoubleArray(0)
    private var constraintWeight = 0.25
    private var orthogonalityTolerance = 0.01

    constructor(fileName: String) : super(fileName) {
        val properties = Properties()
        java.io.File(fileName).inputStream().use { properties.load(it) }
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
        require(explicitBatchSize?.let { it >= 0 } ?: true)
        explicitBatchSize = explicitBatchSize?.takeIf { it > 0 }
        require(n >= 2 && nbatches > 0 && nepoch >= 0)
        require(rate.isFinite() && rate > 0 && margin.isFinite() && margin >= 0)
        require(constraintWeight.isFinite() && constraintWeight >= 0)
        require(orthogonalityTolerance in 0.0..1.0)
    }

    private var hyperplanePrediction: HyperplanePrediction? = null

    override fun clearPredictionCaches() {
        super.clearPredictionCaches()
        hyperplanePrediction = null
    }

    private fun prediction(): HyperplanePrediction =
        hyperplanePrediction ?: HyperplanePrediction(entityVec, relationVec, normals, id2entity, id2relation, useL1Distance)
            .also { hyperplanePrediction = it }

    override fun prepare(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): TransH {
        val entityNames = entities.distinct()
        val relationNames = relations.distinct()
        val entityIds = entityNames.withIndex().associate { it.value to it.index }
        val relationIds = relationNames.withIndex().associate { it.value to it.index }
        require(triples.all { it.first in entityIds && it.second in entityIds && it.third in relationIds }) {
            "Training triples must use declared entities and relations"
        }

        entity2id.clear()
        entity2id.putAll(entityIds)
        relation2id.clear()
        relation2id.putAll(relationIds)
        id2entity = entityNames.withIndex().associate { it.index to it.value }.toMutableMap()
        id2relation = relationNames.withIndex().associate { it.index to it.value }.toMutableMap()
        entityNum = entityNames.size
        relationNum = relationNames.size
        fbH.clear()
        fbL.clear()
        fbR.clear()
        ok.clear()
        entity2num.clear()
        entityVec = emptyArray()
        relationVec = emptyArray()
        normals = emptyArray()
        trainingEntities = emptyArray()
        clearPredictionCaches()

        val heads = Array(relationNum) { mutableSetOf<Int>() }
        val tails = Array(relationNum) { mutableSetOf<Int>() }
        val counts = IntArray(relationNum)
        for ((head, tail, relation) in triples) {
            val h = entityIds.getValue(head)
            val t = entityIds.getValue(tail)
            val r = relationIds.getValue(relation)
            if (Triple(h, r, t) in ok) continue
            add(h, t, r)
            heads[r].add(h)
            tails[r].add(t)
            counts[r]++
        }
        headCorruptionProbability =
            DoubleArray(relationNum) { r ->
                if (method == 0 || counts[r] == 0) {
                    0.5
                } else {
                    val tph = counts[r].toDouble() / heads[r].size
                    val hpt = counts[r].toDouble() / tails[r].size
                    tph / (tph + hpt)
                }
            }
        return this
    }

    override fun run() {
        val bound = 6.0 / sqrt(n.toDouble())

        val gpu = transHBatchSize > 0 && entityNum > 0 && relationNum > 0
        fun randomVector() = DoubleArray(n) { rand(-bound, bound) }
        entityVec = Array(entityNum) { if (gpu) DoubleArray(n) else randomVector().also { norm(it) } }
        normals = Array(relationNum) { if (gpu) DoubleArray(n) else randomVector().also { normalizeNormal(it) } }
        relationVec = Array(relationNum) { if (gpu) DoubleArray(n) else randomVector() }
        trainingEntities = initializeTrainingEntities()
        if (!gpu) for (r in relationVec.indices) {
            val translation = relationVec[r]
            val normal = normals[r]
            val projection = dot(translation, normal)
            for (i in translation.indices) translation[i] -= projection * normal[i]
            norm(translation)
        }
        useL1Distance = false
        clearPredictionCaches()
        res = 0.0
        if (gpu) {
            TransHBatchTrainer(
                trainingEntities, relationVec, normals, l1 = false,
                margin, rate, transHPrecision, constraintWeight, orthogonalityTolerance, initialize = true, initialEntityCount = entityNum,
            ).use { trainer ->
                if (fbH.isNotEmpty() && nepoch > 0) {
                    val probabilities = DoubleArray(relationNum) { 1.0 - headCorruptionProbability[it] }
                    tripleNegativeSampler(trainingEntities.size, fbH, fbL, fbR, probabilities).use { sampler ->
                        val batches = minOf(nbatches, fbH.size)
                        val batchSizes = explicitBatchSize?.let { size ->
                            (fbH.indices step size).map { minOf(size, fbH.size - it) }
                        } ?: (0 until batches).map(::samplesInBatch)
                        repeat(nepoch) { epoch ->
                            trainer.resetLoss()
                            sampler.forEachShuffledBatch(batchSizes, onEmptyBatch = trainer::trainConstraints, action = trainer::train)
                            res = trainer.loss()
                            logger.info("epoch:$epoch $res")
                        }
                    }
                }
                trainer.copyToHost()
            }
            normals.forEach(::normalizeNormal)
            return
        }
        val order = fbH.indices.toMutableList()
        if (order.isEmpty()) return
        val batches = minOf(nbatches, order.size)
        val batchSize = explicitBatchSize ?: (order.size / batches)
        val remainder = if (explicitBatchSize == null) order.size % batches else 0
        repeat(nepoch) { epoch ->
            res = 0.0
            for (i in order.lastIndex downTo 1) {
                val j = randMax(i + 1)
                val value = order[i]
                order[i] = order[j]
                order[j] = value
            }
            var start = 0
            var batch = 0
            while (start < order.size) {
                val end = start + minOf(order.size - start, batchSize + if (batch < remainder) 1 else 0)
                val indices = order.subList(start, end)
                val pairs =
                    indices.mapNotNull { index ->
                        val head = fbH[index]
                        val tail = fbL[index]
                        val relation = fbR[index]
                        val corruptTail = rand(0.0, 1.0) >= headCorruptionProbability[relation]
                        val (replacement, replaceTail) =
                            sampleNegative(head, tail, relation, corruptTail, trainingEntities.size) ?: return@mapNotNull null
                        TrainingPair(head, tail, relation, if (replaceTail) head else replacement, if (replaceTail) replacement else tail)
                    }
                updateBatch(pairs)
                start = end
                batch++
            }
            logger.info("epoch:$epoch $res")
        }
    }

    protected open fun initializeTrainingEntities(): Array<DoubleArray> = entityVec

    internal data class TrainingPair(val head: Int, val tail: Int, val relation: Int, val negativeHead: Int, val negativeTail: Int)

    internal fun updateBatch(pairs: List<TrainingPair>) {
        // Arrays use reference identity, so shared entity/translation vectors receive a single combined update.
        val gradients = mutableMapOf<DoubleArray, DoubleArray>()

        fun gradient(vector: DoubleArray) = gradients.getOrPut(vector) { DoubleArray(n) }
        for ((h, t, r, nh, nt) in pairs) {
            val head = trainingEntities[h]
            val tail = trainingEntities[t]
            val negativeHead = trainingEntities[nh]
            val negativeTail = trainingEntities[nt]
            val translation = relationVec[r]
            val normal = normals[r]
            val positive = residual(head, tail, translation, normal)
            val negative = residual(negativeHead, negativeTail, translation, normal)
            val loss = margin + dot(positive, positive) - dot(negative, negative)
            if (loss <= 0.0) continue
            res += loss
            accumulateScoreGradient(
                head,
                tail,
                normal,
                positive,
                1.0,
                gradient(head),
                gradient(tail),
                gradient(translation),
                gradient(normal),
            )
            accumulateScoreGradient(
                negativeHead,
                negativeTail,
                normal,
                negative,
                -1.0,
                gradient(negativeHead),
                gradient(negativeTail),
                gradient(translation),
                gradient(normal),
            )
        }

        // Equation (4): include every entity and relation in the soft constraints.
        if (constraintWeight > 0.0) {
            for (entity in trainingEntities) {
                val violation = dot(entity, entity) - 1.0
                if (violation > 0.0) {
                    res += constraintWeight * violation
                    val entityGradient = gradient(entity)
                    for (i in entity.indices) entityGradient[i] += 2.0 * constraintWeight * entity[i]
                }
            }
            for (r in relationVec.indices) {
                val translation = relationVec[r]
                val normal = normals[r]
                res += constraintWeight *
                    accumulateOrthogonalityGradient(
                        translation,
                        normal,
                        orthogonalityTolerance,
                        constraintWeight,
                        gradient(translation),
                        gradient(normal),
                    )
            }
        }
        // Sum the gradients before the SGD update, including shared parameters.
        for ((vector, gradient) in gradients) {
            for (i in vector.indices) vector[i] -= rate * gradient[i]
        }
        for (normal in normals) normalizeNormal(normal)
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
        val difference = residual(entityVec[head], entityVec[tail], relationVec[relation], normals[relation])
        return if (useL1Distance) difference.sumOf { abs(it) } else dot(difference, difference)
    }

    private fun rank(
        candidates: Map<String, Int>,
        scoreCandidate: (Int) -> Double,
    ): Map<String, Double> =
        candidates.mapValues { scoreCandidate(it.value) }.entries.sortedBy { it.value }.associate { it.key to it.value }

    override fun predictHead0(
        relation: String,
        tail: String,
    ): Map<String, Double> {
        val r = relation2id[relation] ?: return emptyMap()
        val t = entity2id[tail] ?: return emptyMap()
        if (transHBatchSize > 0 && entityVec.isNotEmpty() && relationVec.isNotEmpty()) return prediction().heads(r, t)
        return rank(entity2id) { score(it, t, r) }
    }

    override fun predictTail0(
        head: String,
        relation: String,
    ): Map<String, Double> {
        val h = entity2id[head] ?: return emptyMap()
        val r = relation2id[relation] ?: return emptyMap()
        if (transHBatchSize > 0 && entityVec.isNotEmpty() && relationVec.isNotEmpty()) return prediction().tails(h, r)
        return rank(entity2id) { score(h, it, r) }
    }

    override fun predictRelation0(
        head: String,
        tail: String,
    ): Map<String, Double> {
        val h = entity2id[head] ?: return emptyMap()
        val t = entity2id[tail] ?: return emptyMap()
        if (transHBatchSize > 0 && entityVec.isNotEmpty() && relationVec.isNotEmpty()) return prediction().relations(h, t)
        return rank(relation2id) { score(h, t, it) }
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

    override fun writeModelData(output: ObjectOutputStream) {
        output.writeObject(vectorFormat)
        output.writeObject(normals)
    }

    override fun readModelData(
        input: ObjectInputStream,
        entities: Array<DoubleArray>,
        relations: Array<DoubleArray>,
    ) {
        try {
            val format = input.readObject()
            if (format != vectorFormat) throw IOException("Unsupported TransH vector format: $format")
            restoreHyperplanes(readNormals(input, entities, relations), false)
        } catch (e: EOFException) {
            throw IOException("TransH hyperplane data is missing", e)
        }
    }

    @Suppress("UNCHECKED_CAST")
    protected fun readNormals(
        input: ObjectInputStream,
        entities: Array<DoubleArray>,
        relations: Array<DoubleArray>,
    ): Array<DoubleArray> {
        val loadedNormals = input.readObject() as? Array<DoubleArray?> ?: throw IOException("Invalid TransH normals")
        val dimension = entities.firstOrNull()?.size ?: relations.firstOrNull()?.size ?: n
        if (dimension < 2 ||
            (entities.asSequence() + relations.asSequence()).any { it.size != dimension || it.any { value -> !value.isFinite() } } ||
            loadedNormals.size != relations.size ||
            loadedNormals.any {
                it == null || it.size != dimension || abs(vecLen(it) - 1.0) > 1e-6 || it.any { value -> !value.isFinite() }
            }
        ) {
            throw IOException("Invalid TransH vector dimensions or hyperplane normals")
        }
        return loadedNormals as Array<DoubleArray>
    }

    protected fun restoreHyperplanes(
        loadedNormals: Array<DoubleArray>,
        legacyL1: Boolean,
    ) {
        normals = loadedNormals
        useL1Distance = legacyL1
        trainingEntities = emptyArray()
        fbH.clear()
        fbL.clear()
        fbR.clear()
        ok.clear()
        entity2num.clear()
        headCorruptionProbability = DoubleArray(loadedNormals.size)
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
