package com.fujitsu.labs.transe

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import mu.KotlinLogging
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
    private val rng = SplittableRandom(System.currentTimeMillis())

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
        entity2id.clear()
        id2entity.clear()
        relation2id.clear()
        id2relation.clear()
        fbH.clear()
        fbL.clear()
        fbR.clear()
        ok.clear()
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
        logger.info("Start Initializing")
        // SplittableRandom is used sequentially; it is not thread-safe.
        entityVec = Array(entityNum) { DoubleArray(n * 2) { standardNormal() } }
        relationVec = Array(relationNum) { DoubleArray(n * 2) { standardNormal() } }
        trainingEntities = initializeTrainingEntities()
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
                val replacement = sampleTrainingNegativeEntity(head, tail, relation, corruptTail)
                val replaceTail = if (replacement == null) !corruptTail else corruptTail
                val j = replacement ?: sampleTrainingNegativeEntity(head, tail, relation, replaceTail)
                updateWithLabel(head, tail, relation, 1)
                if (j != null) updateWithLabel(if (replaceTail) head else j, if (replaceTail) j else tail, relation, -1)
            }
            logger.info("epoch:$epoch $res")
        }
    }

    private fun sampleTrainingNegativeEntity(
        head: Int,
        tail: Int,
        relation: Int,
        corruptTail: Boolean,
    ): Int? {
        // Try random candidates first, then scan once to handle fully connected graphs.
        repeat(32) {
            val candidate = randMax(trainingEntities.size)
            if (isNegative(head, tail, relation, corruptTail, candidate)) return candidate
        }
        val start = randMax(trainingEntities.size)
        for (offset in trainingEntities.indices) {
            val candidate = (start + offset) % trainingEntities.size
            if (isNegative(head, tail, relation, corruptTail, candidate)) return candidate
        }
        return null
    }

    private fun isNegative(
        head: Int,
        tail: Int,
        relation: Int,
        corruptTail: Boolean,
        candidate: Int,
    ): Boolean = if (corruptTail) Triple(head, relation, candidate) !in ok else Triple(candidate, relation, tail) !in ok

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
        stream.close()
    }
}
