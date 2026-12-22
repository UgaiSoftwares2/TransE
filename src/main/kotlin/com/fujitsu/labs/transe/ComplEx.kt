package com.fujitsu.labs.transe

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import mu.KotlinLogging
import java.io.FileInputStream
import java.io.InputStream
import java.util.Properties
import java.util.SplittableRandom

/**
 * ComplExを用いた学習、予測を行うクラス.
 * @author ugai@fujitsu.com
 */
class ComplEx : Embedding {
    private val logger = KotlinLogging.logger {}

    private var relationTmp: Array<DoubleArray> = arrayOf()
    private var entityTmp: Array<DoubleArray> = arrayOf()
    private var relationGradSq: Array<DoubleArray> = arrayOf()
    private var entityGradSq: Array<DoubleArray> = arrayOf()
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

    override fun run() {
        logger.info("Start Initializing")
        val dim = n
        relationVec = Array(relationNum) { DoubleArray(dim * 2) }
        entityVec = Array(entityNum) { DoubleArray(dim * 2) }
        relationGradSq = Array(relationNum) { DoubleArray(dim * 2) }
        entityGradSq = Array(entityNum) { DoubleArray(dim * 2) }
        runBlocking {
            launch(Dispatchers.Default) {
                for (i in 0 until relationNum) {
                    for (ii in 0 until dim * 2) {
                        relationVec[i][ii] = standardNormal()
                    }
                }
            }
            launch(Dispatchers.Default) {
                for (i in 0 until entityNum) {
                    for (ii in 0 until dim * 2) {
                        entityVec[i][ii] = standardNormal()
                    }
                }
            }
        }
        sgd()
    }

    private fun sgd() {
        res = 0.0
        val batchSize = fbH.size / nbatches
        val remainder = fbH.size % nbatches
        logger.info("batchsize: $batchSize")
        for (epoch in 0 until nepoch) {
            res = 0.0
            for (batch in 0 until nbatches) {
                relationTmp = relationVec.clone()
                entityTmp = entityVec.clone()
                for (k in 0 until batchSize + if (batch < remainder) 1 else 0) {
                    val i = randMax(fbH.size)
                    if (randMax(2) == 0) {
                        var j = randMax(entityNum)
                        while (ok.contains(Triple(j, fbR[i], fbL[i]))) {
                            j = randMax(entityNum)
                        }
                        trainKb(fbH[i], fbL[i], fbR[i], j, fbL[i], fbR[i])
                    } else {
                        var j = randMax(entityNum)
                        while (ok.contains(Triple(fbH[i], fbR[i], j))) {
                            j = randMax(entityNum)
                        }
                        trainKb(fbH[i], fbL[i], fbR[i], fbH[i], j, fbR[i])
                    }
                }
                relationVec = relationTmp
                entityVec = entityTmp
            }
            logger.info("epoch:$epoch $res")
        }
    }

    private fun trainKb(
        e1A: Int,
        e2A: Int,
        relA: Int,
        e1B: Int,
        e2B: Int,
        relB: Int,
    ) {
        updateWithLabel(e1A, e2A, relA, 1)
        updateWithLabel(e1B, e2B, relB, -1)
    }

    private fun updateWithLabel(
        e1: Int,
        e2: Int,
        rel: Int,
        label: Int,
    ) {
        val score = scoreTriple(e1, e2, rel)
        val y = label.toDouble()
        val sig = sigmoid(y * score)
        val g = y * (sig - 1.0)
        res += -Math.log(sig)
        val dim = n
        for (k in 0 until dim) {
            val hrIndex = k
            val hiIndex = k + dim
            val trIndex = k
            val tiIndex = k + dim
            val rrIndex = k
            val riIndex = k + dim

            val hr = entityVec[e1][hrIndex]
            val hi = entityVec[e1][hiIndex]
            val tr = entityVec[e2][trIndex]
            val ti = entityVec[e2][tiIndex]
            val rr = relationVec[rel][rrIndex]
            val ri = relationVec[rel][riIndex]

            val dhr = rr * tr + ri * ti
            val dhi = rr * ti - ri * tr
            val drr = hr * tr + hi * ti
            val dri = hr * ti - hi * tr
            val dtr = hr * rr - hi * ri
            val dti = hi * rr + hr * ri

            val gradHr = g * dhr + regWeight * hr
            val gradHi = g * dhi + regWeight * hi
            val gradRr = g * drr + regWeight * rr
            val gradRi = g * dri + regWeight * ri
            val gradTr = g * dtr + regWeight * tr
            val gradTi = g * dti + regWeight * ti

            entityGradSq[e1][hrIndex] += gradHr * gradHr
            entityGradSq[e1][hiIndex] += gradHi * gradHi
            relationGradSq[rel][rrIndex] += gradRr * gradRr
            relationGradSq[rel][riIndex] += gradRi * gradRi
            entityGradSq[e2][trIndex] += gradTr * gradTr
            entityGradSq[e2][tiIndex] += gradTi * gradTi

            entityTmp[e1][hrIndex] -= rate * gradHr / Math.sqrt(entityGradSq[e1][hrIndex] + epsilon)
            entityTmp[e1][hiIndex] -= rate * gradHi / Math.sqrt(entityGradSq[e1][hiIndex] + epsilon)
            relationTmp[rel][rrIndex] -= rate * gradRr / Math.sqrt(relationGradSq[rel][rrIndex] + epsilon)
            relationTmp[rel][riIndex] -= rate * gradRi / Math.sqrt(relationGradSq[rel][riIndex] + epsilon)
            entityTmp[e2][trIndex] -= rate * gradTr / Math.sqrt(entityGradSq[e2][trIndex] + epsilon)
            entityTmp[e2][tiIndex] -= rate * gradTi / Math.sqrt(entityGradSq[e2][tiIndex] + epsilon)
        }
    }

    private fun scoreTriple(
        head: Int,
        tail: Int,
        rel: Int,
    ): Double {
        val dim = n
        var sum = 0.0
        for (k in 0 until dim) {
            val hr = entityVec[head][k]
            val hi = entityVec[head][k + dim]
            val tr = entityVec[tail][k]
            val ti = entityVec[tail][k + dim]
            val rr = relationVec[rel][k]
            val ri = relationVec[rel][k + dim]
            sum += hr * rr * tr
            sum += hi * rr * ti
            sum += hr * ri * ti
            sum -= hi * ri * tr
        }
        return sum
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
