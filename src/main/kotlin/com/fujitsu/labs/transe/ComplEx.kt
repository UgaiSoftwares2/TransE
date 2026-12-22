package com.fujitsu.labs.transe

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import mu.KotlinLogging
import java.io.FileInputStream
import java.io.IOException
import java.io.InputStream
import java.util.Properties

/**
 * ComplExを用いた学習、予測を行うクラス.
 * @author ugai@fujitsu.com
 */
open class ComplEx : Embedding {
    private val logger = KotlinLogging.logger {}

    private var trainingEntities: Array<DoubleArray> = emptyArray()
    private var gradientSquares: Map<DoubleArray, DoubleArray> = emptyMap()
    private var regWeight = 1e-3
    private var epsilon = 1e-8
    private var negativeRatio = 1
    private var validationInterval = 50

    constructor(fileName: String) : super(fileName) {
        loadExtraParams(FileInputStream(fileName))
    }
    constructor() : super() {
        val stream = ClassLoader.getSystemResource("params.properties").openStream()
        loadExtraParams(stream)
    }

    /**
     * ヘッドとテールからリレーションを予測するメソッド.
     */
    override fun predictRelation0(
        head: String,
        tail: String,
    ): Map<String, Double> {
        val headId = entity2id[head] ?: return mapOf()
        val tailId = entity2id[tail] ?: return mapOf()
        val map: MutableMap<String, Double> = mutableMapOf()
        runBlocking {
            relation2id.forEach {
                launch(Dispatchers.Default) {
                    val score = scoreTriple(headId, tailId, it.value)
                    synchronized(map) {
                        map[it.key] = -score
                    }
                }
            }
        }
        return map.toList().sortedBy { it.second }.associate { it.first to it.second }.toMap()
    }

    /**
     * リレーションとテールからヘッドを予測するメソッド.
     */
    override fun predictHead0(
        relation: String,
        tail: String,
    ): Map<String, Double> {
        val relationId = relation2id[relation] ?: return mapOf()
        val tailId = entity2id[tail] ?: return mapOf()
        val map: MutableMap<String, Double> = mutableMapOf()
        runBlocking {
            entity2id.forEach {
                launch(Dispatchers.Default) {
                    val score = scoreTriple(it.value, tailId, relationId)
                    synchronized(map) {
                        map[it.key] = -score
                    }
                }
            }
        }
        return map.toList().sortedBy { it.second }.associate { it.first to it.second }.toMap()
    }

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     */
    override fun predictTail0(
        head: String,
        relation: String,
    ): Map<String, Double> {
        val headId = entity2id[head] ?: return mapOf()
        val relationId = relation2id[relation] ?: return mapOf()
        val map: MutableMap<String, Double> = mutableMapOf()
        runBlocking {
            entity2id.forEach {
                launch(Dispatchers.Default) {
                    val score = scoreTriple(headId, it.value, relationId)
                    synchronized(map) {
                        map[it.key] = -score
                    }
                }
            }
        }
        return map.toList().sortedBy { it.second }.associate { it.first to it.second }.toMap()
    }

    /**
     * 3つ組がナレッジグラフに含まれていそうかどうか予測する.
     */
    override fun classify(
        head: String,
        relation: String,
        tail: String,
        score: Double,
    ): Boolean {
        val headId = entity2id[head] ?: return false
        val relationId = relation2id[relation] ?: return false
        val tailId = entity2id[tail] ?: return false
        return scoreTriple(headId, tailId, relationId) > score
    }

    override fun prepare(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): ComplEx {
        resetTrainingData()
        entityNum = entities.size
        relationNum = relations.size
        runBlocking {
            launch(Dispatchers.Default) {
                for (i in 0 until entities.size) {
                    entity2id[entities[i]] = i
                    id2entity[i] = entities[i]
                }
            }
            launch(Dispatchers.Default) {
                for (i in 0 until relations.size) {
                    relation2id[relations[i]] = i
                    id2relation[i] = relations[i]
                }
            }
        }
        for (triple in triples) {
            add(entity2id[triple.first]!!, entity2id[triple.second]!!, relation2id[triple.third]!!)
        }
        logger.info("relationNum=$relationNum")
        logger.info("entityNum=$entityNum")
        return this
    }

    protected open fun initializeTrainingEntities(): Array<DoubleArray> = entityVec

    protected open fun samplesPerEpoch(): Int = fbH.size

    override fun run() = run(emptyList())

    /**
     * Train with AdaGrad and optionally stop on the first decrease in validation filtered MRR.
     * Additional known triples are used only to filter validation candidates.
     */
    fun run(
        validationTriples: List<Triple<String, String, String>>,
        additionalKnownTriples: List<Triple<String, String, String>> = emptyList(),
    ) {
        require(n in 1..Int.MAX_VALUE / 2) { "Embedding dimension must be positive" }
        require(rate.isFinite() && rate > 0.0) { "Learning rate must be finite and positive" }
        require(nbatches > 0 && nepoch >= 0) { "Invalid batch or epoch count" }
        require(regWeight.isFinite() && regWeight >= 0.0) { "Regularization weight must be finite and non-negative" }
        require(epsilon.isFinite() && epsilon > 0.0) { "AdaGrad epsilon must be finite and positive" }
        require(negativeRatio >= 0 && validationInterval > 0) { "Invalid negative ratio or validation interval" }

        val validation = validationTriples.map { tripleIds(it) }.distinct()
        val known =
            if (validation.isEmpty()) emptySet() else ok + validation + additionalKnownTriples.map { tripleIds(it) }
        clearPredictionCaches()
        adam?.reset()
        logger.info("Start Initializing")
        // SplittableRandom is used sequentially; it is not thread-safe.
        entityVec = Array(entityNum) { DoubleArray(n * 2) { standardNormal() } }
        relationVec = Array(relationNum) { DoubleArray(n * 2) { standardNormal() } }
        trainingEntities = initializeTrainingEntities()
        gradientSquares =
            if (adam == null) {
                (trainingEntities.asSequence() + relationVec.asSequence()).associateWith { DoubleArray(it.size) }
            } else {
                emptyMap()
            }
        entityNdMap0 = emptyMap()
        relationNdMap0 = emptyMap()
        sgd(validation, known)
    }

    private fun tripleIds(triple: Triple<String, String, String>): Triple<Int, Int, Int> {
        val (head, tail, relation) = triple
        return Triple(
            requireNotNull(entity2id[head]) { "Unknown entity: $head" },
            requireNotNull(relation2id[relation]) { "Unknown relation: $relation" },
            requireNotNull(entity2id[tail]) { "Unknown entity: $tail" },
        )
    }

    private fun sgd(
        validation: List<Triple<Int, Int, Int>>,
        known: Set<Triple<Int, Int, Int>>,
    ) {
        val samples = samplesPerEpoch()
        logger.info("samples per epoch: $samples")
        val parameters = (trainingEntities.asSequence() + relationVec.asSequence()).distinct().toList()
        var bestMrr = Double.NEGATIVE_INFINITY
        var bestVectors: List<DoubleArray>? = null
        res = 0.0
        for (epoch in 0 until nepoch) {
            res = 0.0
            for (batch in 0 until minOf(nbatches, samples)) {
                val count = samples / nbatches + if (batch < samples % nbatches) 1 else 0
                val gradients = mutableMapOf<DoubleArray, DoubleArray>()
                repeat(count) {
                    val i = randMax(fbH.size)
                    val head = fbH[i]
                    val tail = fbL[i]
                    val relation = fbR[i]
                    accumulateWithLabel(head, tail, relation, 1, gradients)
                    repeat(negativeRatio) negative@{
                        val (replacement, replaceTail) =
                            sampleNegative(head, tail, relation, randMax(2) == 0, trainingEntities.size) ?: return@negative
                        accumulateWithLabel(
                            if (replaceTail) head else replacement,
                            if (replaceTail) replacement else tail,
                            relation,
                            -1,
                            gradients,
                        )
                    }
                }
                // Algorithm 1: one AdaGrad update on the summed minibatch gradient.
                for ((vector, gradient) in gradients) {
                    if (adam != null) {
                        adam.update(vector, gradient)
                    } else {
                        val squared = gradientSquares.getValue(vector)
                        for (k in vector.indices) {
                            squared[k] += gradient[k] * gradient[k]
                            vector[k] -= rate * gradient[k] / Math.sqrt(squared[k] + epsilon)
                        }
                    }
                }
            }
            logger.info("epoch:$epoch $res")
            epochListener?.invoke(epoch + 1, res)
            if (validation.isNotEmpty() && ((epoch + 1) % validationInterval == 0 || epoch + 1 == nepoch)) {
                val mrr = filteredMrr(validation, known)
                logger.info("validation filtered MRR:$mrr")
                if (mrr < bestMrr) break
                bestMrr = mrr
                bestVectors = parameters.map { it.copyOf() }
            }
        }
        // Restore the best validation checkpoint without breaking shared vector references.
        bestVectors?.let { vectors ->
            for ((parameter, saved) in parameters.zip(vectors)) saved.copyInto(parameter)
        }
    }

    // Identifier triples are ordered (head, relation, tail), as in Embedding.ok.
    internal fun filteredMrr(
        validation: List<Triple<Int, Int, Int>>,
        known: Set<Triple<Int, Int, Int>>,
    ): Double {
        require(validation.isNotEmpty())
        var reciprocalRanks = 0.0
        for ((head, relation, tail) in validation) {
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
            reciprocalRanks += 1.0 / headRank + 1.0 / tailRank
        }
        return reciprocalRanks / (2.0 * validation.size)
    }

    private fun accumulateWithLabel(
        e1: Int,
        e2: Int,
        rel: Int,
        label: Int,
        gradients: MutableMap<DoubleArray, DoubleArray>,
    ) {
        val head = trainingEntities[e1]
        val tail = trainingEntities[e2]
        val relation = relationVec[rel]
        val signedScore = label * scoreTriple(head, tail, relation)
        val g = -label * sigmoid(-signedScore)
        res += maxOf(0.0, -signedScore) + Math.log1p(Math.exp(-Math.abs(signedScore)))

        // Regularize each role in the labeled sample (equation 12).
        // Array identity combines all roles of a shared parameter across the batch.
        val regularizationGradient = 2.0 * regWeight
        val headGradient = gradients.getOrPut(head) { DoubleArray(head.size) }
        val tailGradient = gradients.getOrPut(tail) { DoubleArray(tail.size) }
        val relationGradient = gradients.getOrPut(relation) { DoubleArray(relation.size) }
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
            res += regWeight * (hr * hr + hi * hi + rr * rr + ri * ri + tr * tr + ti * ti)
        }
    }

    internal override fun evaluationScore(
        head: Int,
        relation: Int,
        tail: Int,
    ): Double = -scoreTriple(head, tail, relation)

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

    override fun validateLoadedVectors(
        entities: Array<DoubleArray>,
        relations: Array<DoubleArray>,
        entityIds: Map<Int, String>,
        relationIds: Map<Int, String>,
    ) {
        val dimension = entities.firstOrNull()?.size ?: relations.firstOrNull()?.size ?: n * 2
        if (dimension <= 0 || dimension % 2 != 0 ||
            entities.any { it.size != dimension } || relations.any { it.size != dimension }
        ) {
            throw IOException("ComplEx vectors must have equal real and imaginary dimensions")
        }
    }

    private fun sigmoid(x: Double): Double {
        return if (x >= 0) {
            val z = Math.exp(-x)
            1.0 / (1.0 + z)
        } else {
            val z = Math.exp(x)
            z / (1.0 + z)
        }
    }

    private fun standardNormal(): Double {
        val u1 = Math.max(1e-12, rand(0.0, 1.0))
        val u2 = rand(0.0, 1.0)
        val r = Math.sqrt(-2.0 * Math.log(u1))
        val theta = 2.0 * Math.PI * u2
        return r * Math.cos(theta)
    }

    private fun loadExtraParams(stream: InputStream) {
        val property = Properties()
        stream.use { property.load(it) }
        regWeight = property.getProperty("complex.regWeight")?.toDouble() ?: regWeight
        epsilon = property.getProperty("complex.epsilon")?.toDouble() ?: epsilon
        negativeRatio = property.getProperty("complex.negativeRatio")?.toInt() ?: negativeRatio
        validationInterval = property.getProperty("complex.validationInterval")?.toInt() ?: validationInterval
    }
}
