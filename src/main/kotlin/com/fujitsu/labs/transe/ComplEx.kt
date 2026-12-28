package com.fujitsu.labs.transe

import mu.KotlinLogging
import java.io.File
import java.io.IOException
import java.util.Properties
import java.util.SplittableRandom
import java.util.concurrent.ThreadLocalRandom
import kotlin.math.sqrt

/** ComplEx as described by Trouillon et al. (ICML 2016), equations 10–12 and Algorithm 1. */
class ComplEx private constructor(
    properties: Properties,
) : Embedding(properties) {
    constructor() : this(
        Properties().apply {
            ComplEx::class.java.getResourceAsStream("/params.properties")!!.use { load(it) }
        },
    )

    constructor(fileName: String) : this(Properties().apply { File(fileName).inputStream().use { load(it) } })

    private val logger = KotlinLogging.logger {}
    private val regWeight = properties.getProperty("complex.regWeight", "0.001").toDouble()
    private val epsilon = properties.getProperty("complex.epsilon", "1e-8").toDouble()
    private val negativeRatio = properties.getProperty("complex.negativeRatio", "1").toInt()
    private val validationInterval = properties.getProperty("complex.validationInterval", "50").toInt()

    init {
        require(n <= Int.MAX_VALUE / 2 && rate.isFinite() && rate > 0.0)
        require(regWeight.isFinite() && regWeight >= 0 && epsilon.isFinite() && epsilon > 0)
        require(negativeRatio >= 0 && validationInterval > 0)
    }

    override fun prepare(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): ComplEx {
        prepareGraph(entities, relations, triples)
        entityVec = emptyArray()
        relationVec = emptyArray()
        res = 0.0
        return this
    }

    override fun run() = run(emptyList())

    /** Train with optional early stopping on filtered head and tail MRR. Inputs are (head, tail, relation). */
    fun run(
        validationTriples: List<Triple<String, String, String>>,
        additionalKnownTriples: List<Triple<String, String, String>> = emptyList(),
    ) {
        fun ids(triple: Triple<String, String, String>): Triple<Int, Int, Int> {
            val (head, tail, relation) = triple
            return Triple(entity2id.getValue(head), relation2id.getValue(relation), entity2id.getValue(tail))
        }
        val validation = validationTriples.map(::ids).distinct()
        val known =
            if (validation.isEmpty()) {
                emptySet()
            } else {
                buildSet {
                    for (i in fbH.indices) add(Triple(fbH[i], fbR[i], fbL[i]))
                    addAll(validation)
                    additionalKnownTriples.mapTo(this, ::ids)
                }
            }

        entityVec = initializeRows(entityNum) { DoubleArray(n * 2) { ThreadLocalRandom.current().nextGaussian() } }
        relationVec = initializeRows(relationNum) { DoubleArray(n * 2) { ThreadLocalRandom.current().nextGaussian() } }
        res = 0.0
        if (fbH.isEmpty() || nepoch == 0) return

        val parameters = entityVec.asList() + relationVec.asList()
        val squares = parameters.associateWith { DoubleArray(it.size) }
        val sampler = CoroutineTraining(fbH, fbR, fbL, entityNum, relationNum, false, threads)
        val random = SplittableRandom()
        var bestMrr = Double.NEGATIVE_INFINITY
        var bestVectors: List<DoubleArray>? = null
        for (epoch in 1..nepoch) {
            res = 0.0
            for (batch in 0 until minOf(nbatches, fbH.size)) {
                val samples =
                    sampler.sampleLabeledBatch(
                        samplesInBatch(batch),
                        negativeRatio,
                        threads,
                        random,
                        ::LabeledTriple,
                    )
                val gradients =
                    parallelGradients(samples, threads) { sample, result ->
                        accumulateWithLabel(sample.head, sample.tail, sample.relation, sample.label, result)
                    }
                res += gradients.loss
                for ((row, gradient) in gradients.rows) {
                    val accumulated = squares.getValue(row)
                    for (i in row.indices) {
                        accumulated[i] += gradient[i] * gradient[i]
                        row[i] -= rate * gradient[i] / sqrt(accumulated[i] + epsilon)
                    }
                }
            }
            logger.info { "epoch:$epoch $res" }
            if (validation.isNotEmpty() && (epoch % validationInterval == 0 || epoch == nepoch)) {
                val mrr = filteredMrr(validation, known)
                logger.info { "validation filtered MRR:$mrr" }
                if (mrr < bestMrr) break
                bestMrr = mrr
                bestVectors = parameters.map { it.copyOf() }
            }
        }
        bestVectors?.forEachIndexed { i, row -> row.copyInto(parameters[i]) }
    }

    private data class LabeledTriple(
        val head: Int,
        val tail: Int,
        val relation: Int,
        val label: Int,
    )

    override fun predictHead0(
        relation: String,
        tail: String,
    ) = headScores(relation, tail).ranked()

    override fun predictTail0(
        head: String,
        relation: String,
    ) = tailScores(head, relation).ranked()

    override fun predictRelation0(
        head: String,
        tail: String,
    ) = relationScores(head, tail).ranked()

    override fun headScores(
        relation: String,
        tail: String,
        parallelism: Int,
    ): CandidateScores {
        val r = relation2id[relation] ?: return CandidateScores.fromMap(emptyMap())
        val t = entity2id[tail] ?: return CandidateScores.fromMap(emptyMap())
        return candidateScores(true, relationVec[r].size, parallelism = parallelism) { -scoreTriple(it, t, r) }
    }

    override fun tailScores(
        head: String,
        relation: String,
        parallelism: Int,
    ): CandidateScores {
        val h = entity2id[head] ?: return CandidateScores.fromMap(emptyMap())
        val r = relation2id[relation] ?: return CandidateScores.fromMap(emptyMap())
        return candidateScores(true, relationVec[r].size, parallelism = parallelism) { -scoreTriple(h, it, r) }
    }

    override fun relationScores(
        head: String,
        tail: String,
        parallelism: Int,
    ): CandidateScores {
        val h = entity2id[head] ?: return CandidateScores.fromMap(emptyMap())
        val t = entity2id[tail] ?: return CandidateScores.fromMap(emptyMap())
        return candidateScores(false, entityVec[h].size, parallelism = parallelism) { -scoreTriple(h, t, it) }
    }

    override fun restrictedTailScores(
        head: String,
        relation: String,
        candidates: Set<String>,
        parallelism: Int,
    ): CandidateScores {
        val h = entity2id[head] ?: return CandidateScores.fromMap(emptyMap())
        val r = relation2id[relation] ?: return CandidateScores.fromMap(emptyMap())
        val names = candidates.filter { it in entity2id }
        val ids = IntArray(names.size) { entity2id.getValue(names[it]) }
        return scoreCandidates(ids, names, parallelism, relationVec[r].size) { -scoreTriple(h, it, r) }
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
        return -scoreTriple(h, t, r) < score
    }

    override fun saveVectors(fileName: String) = saveAlignedVectors(fileName)

    override fun loadVectors(fileName: String) =
        loadAlignedVectors(fileName) { marker, _, entities, relations ->
            val width = entities.firstOrNull()?.size ?: relations.firstOrNull()?.size ?: n * 2
            if (marker != null || width == 0 || width % 2 != 0 ||
                entities.any { it.size != width } || relations.any { it.size != width }
            ) {
                throw IOException("Invalid ComplEx vectors")
            }
        }

    internal fun filteredMrr(
        validation: List<Triple<Int, Int, Int>>,
        known: Set<Triple<Int, Int, Int>>,
    ): Double {
        require(validation.isNotEmpty())
        val reciprocalRanks = DoubleArray(validation.size)
        parallelRows(validation.size, threads) { index ->
            val (head, relation, tail) = validation[index]
            val target = scoreTriple(head, tail, relation)
            var headRank = 1
            var tailRank = 1
            for (candidate in entityVec.indices) {
                if (candidate != head && Triple(candidate, relation, tail) !in known &&
                    scoreTriple(candidate, tail, relation) > target
                ) {
                    headRank++
                }
                if (candidate != tail && Triple(head, relation, candidate) !in known &&
                    scoreTriple(head, candidate, relation) > target
                ) {
                    tailRank++
                }
            }
            reciprocalRanks[index] = 1.0 / headRank + 1.0 / tailRank
        }
        return reciprocalRanks.sum() / (2.0 * validation.size)
    }

    private fun accumulateWithLabel(
        e1: Int,
        e2: Int,
        rel: Int,
        label: Int,
        gradients: BatchGradients,
    ) {
        val head = entityVec[e1]
        val tail = entityVec[e2]
        val relation = relationVec[rel]
        val signedScore = label * scoreTriple(head, tail, relation)
        val g = -label * sigmoid(-signedScore)
        gradients.loss += maxOf(0.0, -signedScore) + Math.log1p(Math.exp(-Math.abs(signedScore)))

        // Regularize each role in the labeled sample (equation 12).
        // Array identity combines all roles of a shared parameter across the batch.
        val regularizationGradient = 2.0 * regWeight
        val headGradient = gradients.gradient(head)
        val tailGradient = gradients.gradient(tail)
        val relationGradient = gradients.gradient(relation)
        val dim = head.size / 2
        for (k in 0 until dim) {
            val imaginary = k + dim
            val hr = head[k]
            val hi = head[imaginary]
            val tr = tail[k]
            val ti = tail[imaginary]
            val rr = relation[k]
            val ri = relation[imaginary]

            headGradient[k] += g * (rr * tr + ri * ti) + regularizationGradient * hr
            headGradient[imaginary] += g * (rr * ti - ri * tr) + regularizationGradient * hi
            relationGradient[k] += g * (hr * tr + hi * ti) + regularizationGradient * rr
            relationGradient[imaginary] += g * (hr * ti - hi * tr) + regularizationGradient * ri
            tailGradient[k] += g * (hr * rr - hi * ri) + regularizationGradient * tr
            tailGradient[imaginary] += g * (hi * rr + hr * ri) + regularizationGradient * ti
            gradients.loss += regWeight * (hr * hr + hi * hi + rr * rr + ri * ri + tr * tr + ti * ti)
        }
    }

    private fun scoreTriple(
        head: Int,
        tail: Int,
        rel: Int,
    ): Double = scoreTriple(entityVec[head], entityVec[tail], relationVec[rel])

    private fun scoreTriple(
        head: DoubleArray,
        tail: DoubleArray,
        relation: DoubleArray,
    ): Double {
        val dim = head.size / 2
        var sum = 0.0
        for (k in 0 until dim) {
            val hr = head[k]
            val hi = head[k + dim]
            val tr = tail[k]
            val ti = tail[k + dim]
            val rr = relation[k]
            val ri = relation[k + dim]
            sum += hr * rr * tr
            sum += hi * rr * ti
            sum += hr * ri * ti
            sum -= hi * ri * tr
        }
        return sum
    }

    private fun sigmoid(x: Double): Double =
        if (x >= 0) {
            val z = Math.exp(-x)
            1.0 / (1.0 + z)
        } else {
            val z = Math.exp(x)
            z / (1.0 + z)
        }
}
