package com.fujitsu.labs.transe

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import mu.KotlinLogging
import org.nd4j.linalg.api.buffer.DataType
import org.nd4j.linalg.factory.Nd4j
import java.io.FileInputStream
import java.io.IOException
import java.io.InputStream
import java.util.Properties
import java.util.SplittableRandom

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
    private var complexBatchSize = 1024
    private var complexPrecision = DataType.DOUBLE
    private var complexPrediction: ComplexPrediction? = null
    private var negativeRatio = 1
    private var validationInterval = 50
    private val rng = SplittableRandom(System.currentTimeMillis())

    constructor(fileName: String) : super(fileName) {
        loadExtraParams(FileInputStream(fileName))
    }
    constructor() : super() {
        val stream = ClassLoader.getSystemResource("params.properties").openStream()
        loadExtraParams(stream)
    }

    override fun clearPredictionCaches() {
        super.clearPredictionCaches()
        complexPrediction = null
    }

    @Synchronized
    private fun prediction(): ComplexPrediction =
        complexPrediction ?: ComplexPrediction(entityVec, relationVec, id2entity, id2relation, entity2id, relation2id)
            .also { complexPrediction = it }

    /**
     * ヘッドとテールからリレーションを予測するメソッド.
     */
    override fun predictRelation0(
        head: String,
        tail: String,
    ): Map<String, Double> {
        val headId = entity2id[head] ?: return mapOf()
        val tailId = entity2id[tail] ?: return mapOf()
        if (complexBatchSize > 0 && entityVec.isNotEmpty() && relationVec.isNotEmpty() && entityVec[0].isNotEmpty()) return prediction().relations(headId, tailId)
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
        if (complexBatchSize > 0 && entityVec.isNotEmpty() && relationVec.isNotEmpty() && entityVec[0].isNotEmpty()) return prediction().heads(relationId, tailId)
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
        if (complexBatchSize > 0 && entityVec.isNotEmpty() && relationVec.isNotEmpty() && entityVec[0].isNotEmpty()) return prediction().tails(headId, relationId)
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
        logger.info("Start Initializing")
        // SplittableRandom is used sequentially; it is not thread-safe.
        entityVec = initializeVectors(entityNum)
        relationVec = initializeVectors(relationNum)
        trainingEntities = initializeTrainingEntities()
        res = 0.0
        gradientSquares = emptyMap()
        if (complexBatchSize > 0 && n > 0 && trainingEntities.isNotEmpty() && relationVec.isNotEmpty()) {
            ComplExBatchTrainer(trainingEntities, relationVec, rate, 2.0 * regWeight, epsilon, complexPrecision).use { trainer ->
                if (samplesPerEpoch() > 0 && nepoch > 0) {
                    tripleNegativeSampler(trainingEntities.size, fbH, fbL, fbR, DoubleArray(relationNum) { 0.5 }).use { sampler ->
                        val parameters = (trainingEntities.asSequence() + relationVec.asSequence()).distinct().toList()
                        var bestMrr = Double.NEGATIVE_INFINITY
                        var bestVectors: List<DoubleArray>? = null
                        val sizes = (0 until minOf(nbatches, samplesPerEpoch())).flatMap { batch ->
                            val count = samplesPerEpoch() / nbatches + if (batch < samplesPerEpoch() % nbatches) 1 else 0
                            (0 until count step complexBatchSize).map { minOf(complexBatchSize, count - it) }
                        }
                        for (epoch in 0 until nepoch) {
                            trainer.resetLoss()
                            sampler.forEachLabeledBatchSizes(sizes, negativeRatio, trainer::train)
                            res = trainer.loss()
                            logger.info("epoch:$epoch $res")
                            if (validation.isNotEmpty() && ((epoch + 1) % validationInterval == 0 || epoch + 1 == nepoch)) {
                                trainer.copyToHost()
                                val mrr = filteredMrr(validation, known)
                                logger.info("validation filtered MRR:$mrr")
                                if (mrr < bestMrr) break
                                bestMrr = mrr
                                bestVectors = parameters.map { it.copyOf() }
                            }
                        }
                        trainer.copyToHost()
                        bestVectors?.forEachIndexed { index, vector -> vector.copyInto(parameters[index]) }
                    }
                }
                if (samplesPerEpoch() == 0 || nepoch == 0) trainer.copyToHost()
            }
            return
        }
        gradientSquares =
            (trainingEntities.asSequence() + relationVec.asSequence())
                .associateWith { DoubleArray(it.size) }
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
        val parameters = gradientSquares.keys.toList()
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
                    val squared = gradientSquares.getValue(vector)
                    for (k in vector.indices) {
                        squared[k] += gradient[k] * gradient[k]
                        vector[k] -= rate * gradient[k] / Math.sqrt(squared[k] + epsilon)
                    }
                }
            }
            logger.info("epoch:$epoch $res")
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

    private fun initializeVectors(count: Int): Array<DoubleArray> {
        if (complexBatchSize == 0 || n <= 0) return Array(count) { DoubleArray(n * 2) { standardNormal() } }
        // The existing initialization hook can replace or modify host vectors.
        // Generate standard normals on the backend before exposing them to that hook.
        val vectors = Array(count) { DoubleArray(0) }
        for (start in 0 until count step 8192) {
            val size = minOf(8192, count - start)
            Nd4j.randn(complexPrecision, size.toLong(), 2L * n).use { block ->
                val values = block.toDoubleMatrix()
                for (i in values.indices) vectors[start + i] = values[i]
            }
        }
        return vectors
    }

    private fun standardNormal(): Double {
        val u1 = Math.max(1e-12, rng.nextDouble())
        val u2 = rng.nextDouble()
        val r = Math.sqrt(-2.0 * Math.log(u1))
        val theta = 2.0 * Math.PI * u2
        return r * Math.cos(theta)
    }

    private fun loadExtraParams(stream: InputStream) {
        val property = Properties()
        stream.use { property.load(it) }
        regWeight = property.getProperty("complex.regWeight")?.toDouble() ?: regWeight
        epsilon = property.getProperty("complex.epsilon")?.toDouble() ?: epsilon
        complexBatchSize = property.getProperty("complex.batchSize", "1024").toInt()
        require(complexBatchSize >= 0) { "complex.batchSize must be non-negative" }
        complexPrecision = when (property.getProperty("complex.precision", "float64").trim().lowercase()) {
            "float32" -> DataType.FLOAT
            "float64" -> DataType.DOUBLE
            else -> throw IllegalArgumentException("complex.precision must be float32 or float64")
        }
        stream.close()
        negativeRatio = property.getProperty("complex.negativeRatio")?.toInt() ?: negativeRatio
        validationInterval = property.getProperty("complex.validationInterval")?.toInt() ?: validationInterval
    }
}
