package com.fujitsu.labs.transe

import mu.KotlinLogging
import java.io.IOException
import java.io.ObjectInputStream
import java.io.ObjectOutputStream
import kotlin.math.abs
import kotlin.math.sign

/**
 * TransU with relation-specific TransH hyperplanes.
 * Entities and predicates with the same identifier share their translation vector.
 */
class TransUTransH : Embedding {
    constructor(fileName: String) : super(fileName)
    constructor() : super()

    private val logger = KotlinLogging.logger {}
    private var useL1Distance = l1Flag
    private var normals: Array<DoubleArray> = emptyArray()
    private var trainingEntities: Array<DoubleArray> = emptyArray()
    private var trainingRelationIds: IntArray = intArrayOf()
    private var tailProbability = doubleArrayOf()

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
    ): TransUTransH {
        val entityNames = entities.toSet()
        val relationNames = relations.toSet()
        require(triples.all { it.first in entityNames && it.second in entityNames && it.third in relationNames }) {
            "Training triples must use declared entities and relations"
        }
        resetTrainingData()
        entityVec = emptyArray()
        relationVec = emptyArray()
        normals = emptyArray()
        trainingEntities = emptyArray()
        trainingRelationIds = intArrayOf()
        entities.distinct().forEachIndexed { id, name ->
            entity2id[name] = id
            id2entity[id] = name
        }
        relations.distinct().forEachIndexed { id, name ->
            relation2id[name] = id
            id2relation[id] = name
        }
        entityNum = entity2id.size
        relationNum = relation2id.size
        val heads = Array(relationNum) { mutableSetOf<Int>() }
        val tails = Array(relationNum) { mutableSetOf<Int>() }
        for ((head, tail, relation) in triples) {
            val h = entity2id.getValue(head)
            val t = entity2id.getValue(tail)
            val r = relation2id.getValue(relation)
            if (Triple(h, r, t) in ok) continue
            add(h, t, r)
            heads[r].add(h)
            tails[r].add(t)
        }
        // Bernoulli corruption: relations with more tails per head favor head replacement.
        tailProbability =
            DoubleArray(relationNum) { r ->
                if (method == 0 || heads[r].isEmpty()) {
                    0.5
                } else {
                    heads[r].size.toDouble() / (heads[r].size + tails[r].size)
                }
            }
        return this
    }

    override fun run() {
        require(n >= 2) { "TransUTransH dimension must be at least two" }
        require(rate.isFinite() && rate > 0) { "Learning rate must be finite and positive" }
        require(margin.isFinite() && margin >= 0) { "Margin must be finite and non-negative" }
        require(nepoch >= 0) { "Epoch count must be non-negative" }
        useL1Distance = l1Flag
        val gpu = transHBatchSize > 0 && entityNum > 0 && relationNum > 0
        entityVec = Array(entityNum) { if (gpu) DoubleArray(n) else randomVector() }
        relationVec = Array(relationNum) { if (gpu) DoubleArray(n) else randomVector() }
        normals = Array(relationNum) { if (gpu) DoubleArray(n) else randomVector().also { normalizeNormal(it) } }
        trainingEntities = shareTrainingVectors(entityVec, relationVec, entity2id, id2relation)
        trainingRelationIds = IntArray(trainingEntities.size) { -1 }
        var next = entityNum
        for ((id, name) in id2relation) {
            trainingRelationIds[entity2id[name] ?: next++] = id
            if (!gpu) constrainTranslation(id)
        }
        clearPredictionCaches()
        res = 0.0

        if (gpu) {
            TransHBatchTrainer(
                trainingEntities, relationVec, normals, shared = true, l1 = useL1Distance,
                margin, rate, transHPrecision, initialize = true,
            ).use { trainer ->
                if (fbH.isNotEmpty() && nepoch > 0) {
                    tripleNegativeSampler(trainingEntities.size, fbH, fbL, fbR, tailProbability).use { sampler ->
                        repeat(nepoch) { epoch ->
                            trainer.resetLoss()
                            sampler.forEachTranslationBatch(fbH.size, transHBatchSize, trainer::train)
                            res = trainer.loss()
                            logger.info("epoch:$epoch $res")
                        }
                    }
                }
                trainer.copyToHost()
            }
            for (r in normals.indices) {
                normalizeNormal(normals[r])
                constrainTranslation(r)
            }
            return
        }

        repeat(nepoch) { epoch ->
            res = 0.0
            for (sample in fbH.indices) {
                val i = randMax(fbH.size)
                val h = fbH[i]
                val t = fbL[i]
                val r = fbR[i]
                val corruptTail = rand(0.0, 1.0) < tailProbability[r]
                val (j, replaceTail) = sampleNegative(h, t, r, corruptTail, trainingEntities.size) ?: continue
                train(h, t, r, if (replaceTail) h else j, if (replaceTail) j else t)
            }
            logger.info("epoch:$epoch $res")
        }
    }

    private fun randomVector(): DoubleArray = DoubleArray(n) { randn(0.0, 1.0 / n, -1.0, 1.0) }.also { norm(it) }

    private fun dot(
        a: DoubleArray,
        b: DoubleArray,
    ): Double = a.indices.sumOf { a[it] * b[it] }

    private fun normalizeNormal(normal: DoubleArray) {
        val length = vecLen(normal)
        if (length == 0.0) {
            normal[0] = 1.0
        } else {
            for (i in normal.indices) normal[i] /= length
        }
    }

    private fun constrainTranslation(relation: Int) {
        val translation = relationVec[relation]
        val normal = normals[relation]
        val component = dot(translation, normal)
        for (i in translation.indices) translation[i] -= component * normal[i]
        norm(translation)
    }

    private fun difference(
        h: DoubleArray,
        t: DoubleArray,
    ): DoubleArray = DoubleArray(h.size) { h[it] - t[it] }

    private fun distance(residual: DoubleArray): Double = residual.sumOf { if (useL1Distance) abs(it) else it * it }

    private fun train(
        h: Int,
        t: Int,
        r: Int,
        negativeHead: Int,
        negativeTail: Int,
    ) {
        val head = trainingEntities[h]
        val tail = trainingEntities[t]
        val nh = trainingEntities[negativeHead]
        val nt = trainingEntities[negativeTail]
        val translation = relationVec[r]
        val normal = normals[r]
        val positiveDifference = difference(head, tail)
        val negativeDifference = difference(nh, nt)
        val positive = TransH.residual(head, tail, translation, normal)
        val negative = TransH.residual(nh, nt, translation, normal)
        val loss = margin + distance(positive) - distance(negative)
        if (loss <= 0.0) return
        res += loss

        // Compute all gradients from the old values before updating shared vectors.
        val p = DoubleArray(n) { if (useL1Distance) sign(positive[it]) else 2 * positive[it] }
        val q = DoubleArray(n) { if (useL1Distance) sign(negative[it]) else 2 * negative[it] }
        val wp = dot(normal, p)
        val wq = dot(normal, q)
        val wd = dot(normal, positiveDifference)
        val wn = dot(normal, negativeDifference)
        for (i in 0 until n) {
            val positiveGradient = p[i] - wp * normal[i]
            val negativeGradient = q[i] - wq * normal[i]
            val normalGradient =
                -wd * p[i] - wp * positiveDifference[i] + wn * q[i] + wq * negativeDifference[i]
            head[i] -= rate * positiveGradient
            tail[i] += rate * positiveGradient
            nh[i] += rate * negativeGradient
            nt[i] -= rate * negativeGradient
            translation[i] -= rate * (p[i] - q[i])
            normal[i] -= rate * normalGradient
        }
        normalizeNormal(normal)
        constrainTranslation(r)
        for (id in setOf(h, t, negativeHead, negativeTail)) {
            norm(trainingEntities[id])
            // An entity update can also change another predicate's translation.
            val sharedRelation = trainingRelationIds[id]
            if (sharedRelation >= 0 && sharedRelation != r) constrainTranslation(sharedRelation)
        }
    }

    private fun score(
        head: Int,
        relation: Int,
        tail: Int,
    ): Double = distance(TransH.residual(entityVec[head], entityVec[tail], relationVec[relation], normals[relation]))

    private fun rank(
        candidates: Map<String, Int>,
        score: (Int) -> Double,
    ): Map<String, Double> = candidates.mapValues { score(it.value) }.toList().sortedBy { it.second }.toMap()

    override fun predictTail0(
        head: String,
        relation: String,
    ): Map<String, Double> {
        val h = entity2id[head] ?: return emptyMap()
        val r = relation2id[relation] ?: return emptyMap()
        if (transHBatchSize > 0 && entityVec.isNotEmpty() && relationVec.isNotEmpty()) return prediction().tails(h, r)
        return rank(entity2id) { score(h, r, it) }
    }

    override fun predictHead0(
        relation: String,
        tail: String,
    ): Map<String, Double> {
        val r = relation2id[relation] ?: return emptyMap()
        val t = entity2id[tail] ?: return emptyMap()
        if (transHBatchSize > 0 && entityVec.isNotEmpty() && relationVec.isNotEmpty()) return prediction().heads(r, t)
        return rank(entity2id) { score(it, r, t) }
    }

    override fun predictRelation0(
        head: String,
        tail: String,
    ): Map<String, Double> {
        val h = entity2id[head] ?: return emptyMap()
        val t = entity2id[tail] ?: return emptyMap()
        if (transHBatchSize > 0 && entityVec.isNotEmpty() && relationVec.isNotEmpty()) return prediction().relations(h, t)
        return rank(relation2id) { score(h, it, t) }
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
        return score(h, r, t) < score
    }

    override fun validateLoadedVectors(
        entities: Array<DoubleArray>,
        relations: Array<DoubleArray>,
        entityIds: Map<Int, String>,
        relationIds: Map<Int, String>,
    ) {
        val dimension = entities.firstOrNull()?.size ?: relations.firstOrNull()?.size ?: n
        if (dimension < 2 ||
            (entities.asSequence() + relations.asSequence()).any { it.size != dimension || it.any { value -> !value.isFinite() } }
        ) {
            throw IOException("Invalid TransUTransH embedding vectors")
        }
        restoreSharedVectors(entities, relations, entityIds, relationIds)
    }

    override fun writeModelData(output: ObjectOutputStream) {
        output.writeObject(VECTOR_FORMAT)
        output.writeObject(normals)
        output.writeBoolean(useL1Distance)
    }

    override fun readModelData(
        input: ObjectInputStream,
        entities: Array<DoubleArray>,
        relations: Array<DoubleArray>,
    ) {
        val format = input.readObject()
        if (format != VECTOR_FORMAT && format != LEGACY_VECTOR_FORMAT) {
            throw IOException("Unsupported TransUTransH vector format: $format")
        }
        val vectors = input.readObject() as? Array<*> ?: throw IOException("Invalid TransUTransH normals")
        if (vectors.size != relations.size) throw IOException("Invalid TransUTransH normal count")
        val loadedNormals =
            Array(relations.size) { id ->
                val normal = vectors[id] as? DoubleArray ?: throw IOException("Invalid TransUTransH normal")
                if (normal.size != relations[id].size || normal.any { !it.isFinite() } ||
                    abs(vecLen(normal) - 1.0) > 1e-8 || abs(dot(normal, relations[id])) > 1e-8
                ) {
                    throw IOException("Invalid TransUTransH hyperplane")
                }
                normal
            }
        val loadedUseL1Distance = if (format == VECTOR_FORMAT) input.readBoolean() else l1Flag
        normals = loadedNormals
        useL1Distance = loadedUseL1Distance
        resetTrainingData()
        trainingEntities = emptyArray()
        trainingRelationIds = intArrayOf()
        tailProbability = doubleArrayOf()
    }

    private companion object {
        const val VECTOR_FORMAT = "TransUTransH:2"
        const val LEGACY_VECTOR_FORMAT = "TransUTransH:1"
    }
}
