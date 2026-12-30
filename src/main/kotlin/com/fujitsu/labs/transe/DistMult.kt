package com.fujitsu.labs.transe

import mu.KotlinLogging
import java.io.File
import java.io.IOException
import java.util.Properties
import java.util.concurrent.ThreadLocalRandom
import kotlin.math.sqrt

/** The diagonal bilinear model of Yang et al. (ICLR 2015), equations 2 and 3. */
class DistMult private constructor(
    properties: Properties,
) : Embedding(properties) {
    constructor() : this(
        Properties().apply {
            DistMult::class.java.getResourceAsStream("/params.properties")!!.use { load(it) }
        },
    )

    constructor(fileName: String) : this(Properties().apply { File(fileName).inputStream().use { load(it) } })

    private val logger = KotlinLogging.logger {}
    private val regWeight = properties.getProperty("distmult.regWeight", "0.0001").toDouble()
    private val epsilon = properties.getProperty("distmult.epsilon", "1e-8").toDouble()

    init {
        require(rate.isFinite() && rate > 0 && margin.isFinite() && margin >= 0)
        require(regWeight.isFinite() && regWeight >= 0 && epsilon.isFinite() && epsilon > 0)
    }

    override fun prepare(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): DistMult {
        prepareGraph(entities, relations, triples)
        entityVec = emptyArray()
        relationVec = emptyArray()
        res = 0.0
        return this
    }

    override fun run() {
        val bound = sqrt(3.0 / n)

        fun randomRow() = DoubleArray(n) { rand(-bound, bound) }

        entityVec = initializeRows(entityNum) { randomRow().also(::normalizeUnit) }
        relationVec = initializeRows(relationNum, ::randomRow)
        res = 0.0
        if (fbH.isEmpty() || nepoch == 0) return

        val entitySquares = entityVec.associateWith { DoubleArray(n) }
        val relationSquares = Array(relationNum) { DoubleArray(n) }
        val sampler = batchSampler()
        val order = fbH.indices.toMutableList()
        repeat(nepoch) { epoch ->
            order.shuffle()
            res = 0.0
            var start = 0
            for (batch in 0 until minOf(nbatches, order.size)) {
                val end = start + samplesInBatch(batch)
                val gradients =
                    parallelGradients(order.subList(start, end), threads) { sample, result ->
                        val head = fbH[sample]
                        val tail = fbL[sample]
                        val relation = fbR[sample]
                        val random = ThreadLocalRandom.current()
                        sampler.negativeEntityFor(sample, false, random)?.let {
                            accumulatePair(head, tail, it, tail, relation, result)
                        }
                        sampler.negativeEntityFor(sample, true, random)?.let {
                            accumulatePair(head, tail, head, it, relation, result)
                        }
                    }
                res += gradients.loss
                for ((row, gradient) in gradients.rows) {
                    val squares = entitySquares[row] ?: continue
                    for (i in row.indices) row[i] -= adagradStep(gradient[i], squares, i)
                    normalizeUnit(row)
                }
                for ((relation, row) in relationVec.withIndex()) {
                    val gradient = gradients.rows[row]
                    if (gradient == null && regWeight == 0.0) continue
                    for (i in row.indices) {
                        val value = row[i]
                        res += regWeight * value * value
                        val derivative = (gradient?.get(i) ?: 0.0) + 2.0 * regWeight * value
                        row[i] -= adagradStep(derivative, relationSquares[relation], i)
                    }
                }
                start = end
            }
            logger.info { "epoch:${epoch + 1} $res" }
        }
    }

    private fun adagradStep(
        derivative: Double,
        squares: DoubleArray,
        index: Int,
    ): Double {
        squares[index] += derivative * derivative
        return rate * (derivative / sqrt(squares[index] + epsilon))
    }

    private fun normalizeUnit(row: DoubleArray) {
        val length = vecLen(row)
        if (length == 0.0) {
            row[0] = 1.0
        } else {
            for (i in row.indices) row[i] /= length
        }
    }

    private fun accumulatePair(
        head: Int,
        tail: Int,
        negativeHead: Int,
        negativeTail: Int,
        relation: Int,
        result: BatchGradients,
    ) {
        val loss = margin - scoreTriple(head, tail, relation) + scoreTriple(negativeHead, negativeTail, relation)
        if (loss <= 0.0) return
        result.loss += loss
        accumulateScoreGradient(head, tail, relation, -1.0, result)
        accumulateScoreGradient(negativeHead, negativeTail, relation, 1.0, result)
    }

    private fun accumulateScoreGradient(
        head: Int,
        tail: Int,
        relation: Int,
        sign: Double,
        result: BatchGradients,
    ) {
        val h = entityVec[head]
        val t = entityVec[tail]
        val r = relationVec[relation]
        val dh = result.gradient(h)
        val dt = result.gradient(t)
        val dr = result.gradient(r)
        for (i in h.indices) {
            dh[i] += sign * (t[i] * r[i])
            dt[i] += sign * (h[i] * r[i])
            dr[i] += sign * (h[i] * t[i])
        }
    }

    private fun scoreTriple(
        head: Int,
        tail: Int,
        relation: Int,
    ): Double {
        val h = entityVec[head]
        val t = entityVec[tail]
        val r = relationVec[relation]
        var score = 0.0
        for (i in h.indices) score += (h[i] * t[i]) * r[i]
        return score
    }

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

    override fun saveVectors(fileName: String) = saveAlignedVectors(fileName) { it.writeObject("DistMult") }

    override fun loadVectors(fileName: String) =
        loadAlignedVectors(fileName) { marker, _, entities, relations ->
            val width = entities.firstOrNull()?.size ?: relations.firstOrNull()?.size ?: n
            if (marker != "DistMult" || width == 0 ||
                entities.any { it.size != width } || relations.any { it.size != width }
            ) {
                throw IOException("Invalid DistMult vectors")
            }
        }
}
