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

    override fun run() {
        clearPredictionCaches()
        logger.info("Start Initializing")
        // SplittableRandom is used sequentially; it is not thread-safe.
        entityVec = initializeVectors(entityNum)
        relationVec = initializeVectors(relationNum)
        trainingEntities = initializeTrainingEntities()
        res = 0.0
        gradientSquares = emptyMap()
        if (complexBatchSize > 0 && n > 0 && trainingEntities.isNotEmpty() && relationVec.isNotEmpty()) {
            ComplExBatchTrainer(trainingEntities, relationVec, rate, regWeight, epsilon, complexPrecision).use { trainer ->
                if (samplesPerEpoch() > 0 && nepoch > 0) {
                    tripleNegativeSampler(trainingEntities.size, fbH, fbL, fbR, DoubleArray(relationNum) { 0.5 }).use { sampler ->
                        repeat(nepoch) { epoch ->
                            trainer.resetLoss()
                            sampler.forEachLabeledBatch(samplesPerEpoch(), complexBatchSize, trainer::train)
                            res = trainer.loss()
                            logger.info("epoch:$epoch $res")
                        }
                    }
                }
                trainer.copyToHost()
            }
            return
        }
        gradientSquares =
            (trainingEntities.asSequence() + relationVec.asSequence())
                .associateWith { DoubleArray(it.size) }
        entityNdMap0 = emptyMap()
        relationNdMap0 = emptyMap()
        sgd()
    }

    private fun sgd() {
        val samples = samplesPerEpoch()
        logger.info("samples per epoch: $samples")
        for (epoch in 0 until nepoch) {
            res = 0.0
            for (k in 0 until samples) {
                val i = randMax(fbH.size)
                val head = fbH[i]
                val tail = fbL[i]
                val relation = fbR[i]
                val corruptTail = randMax(2) == 0
                val replacement = negativeEntity(head, tail, relation, corruptTail, trainingEntities.size)
                val replaceTail = if (replacement == null) !corruptTail else corruptTail
                val j = replacement ?: negativeEntity(head, tail, relation, replaceTail, trainingEntities.size)
                updateWithLabel(head, tail, relation, 1)
                if (j != null) updateWithLabel(if (replaceTail) head else j, if (replaceTail) j else tail, relation, -1)
            }
            logger.info("epoch:$epoch $res")
        }
    }

    private fun updateWithLabel(
        e1: Int,
        e2: Int,
        rel: Int,
        label: Int,
    ) {
        val head = trainingEntities[e1]
        val tail = trainingEntities[e2]
        val relation = relationVec[rel]
        val signedScore = label * scoreTriple(head, tail, relation)
        val g = -label * sigmoid(-signedScore)
        res += maxOf(0.0, -signedScore) + Math.log1p(Math.exp(-Math.abs(signedScore)))

        // DoubleArray keys use reference equality. Every occurrence of the same
        // parameter contributes to one gradient and one AdaGrad update.
        val gradients = mutableMapOf<DoubleArray, DoubleArray>()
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

            headGradient[k] += g * (rr * tr + ri * ti) + regWeight * hr
            headGradient[imaginary] += g * (rr * ti - ri * tr) + regWeight * hi
            relationGradient[k] += g * (hr * tr + hi * ti) + regWeight * rr
            relationGradient[imaginary] += g * (hr * ti - hi * tr) + regWeight * ri
            tailGradient[k] += g * (hr * rr - hi * ri) + regWeight * tr
            tailGradient[imaginary] += g * (hi * rr + hr * ri) + regWeight * ti
        }
        for ((vector, gradient) in gradients) {
            val squared = gradientSquares.getValue(vector)
            for (k in vector.indices) {
                squared[k] += gradient[k] * gradient[k]
                vector[k] -= rate * gradient[k] / Math.sqrt(squared[k] + epsilon)
            }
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
        property.load(stream)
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
    }
}
