/*
 * To change this license header, choose License Headers in Project Properties.
 * To change this template file, choose Tools | Templates
 * and open the template in the editor.
 */
package com.fujitsu.labs.transe

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import mu.KotlinLogging
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.ObjectInputStream
import java.io.ObjectOutputStream
import kotlin.system.measureTimeMillis

/**
 * TransEを用いた学習、予測を行うクラス.
 * @author ugai@fujitsu.com
 */
class TransE : Embedding {

    private val logger = KotlinLogging.logger {}

    constructor(fileName: String) : super(fileName)
    constructor() : super()

    /**
     * ヘッドとテールからリレーションを予測するメソッド.
     */
    override fun predictRelation0(head: String, tail: String): Map<String, Double> = relationScores(head, tail).ranked()

    internal override fun relationScores(head: String, tail: String): CandidateScores {
        val query = arraySub(entityVec[entity2id.getValue(tail)], entityVec[entity2id.getValue(head)])
        return candidateScores(false, query.size) { euc.d(query, relationVec[it]) }
    }

    /**
     * リレーションとテールからヘッドを予測するメソッド.
     */
    override fun predictHead0(relation: String, tail: String): Map<String, Double> = headScores(relation, tail).ranked()

    internal override fun headScores(relation: String, tail: String): CandidateScores {
        val query = arraySub(entityVec[entity2id.getValue(tail)], relationVec[relation2id.getValue(relation)])
        return candidateScores(true, query.size) { euc.d(query, entityVec[it]) }
    }

    /**
     * 3つ組がナレッジグラフに含まれていそうかどうか予測する
     */
    override fun classify(head: String, relation: String, tail: String, score: Double): Boolean {
        val vecH = entityVec[entity2id[head]!!]
        val vecR = relationVec[relation2id[relation]!!]
        val vecT = entityVec[entity2id[tail]!!]
        val distance = euc.d(vecT, arrayAdd(vecH, vecR))
        logger.debug { "Distance: $distance" }
        return (distance < score)
    }

    /**
     * scoreより近いものでナレッジグラフを作成する
     */
    fun constructKG(score: Double): List<Triple<String, String, String>> {
        val workers = minOf(threads, entityVec.size)
        if (workers == 0) return emptyList()
        val results = Array(workers) { mutableListOf<Triple<String, String, String>>() }
        runBlocking {
            repeat(workers) { worker ->
                launch(Dispatchers.Default) {
                    val start = worker * entityVec.size / workers
                    val end = (worker + 1) * entityVec.size / workers
                    val local = results[worker]
                    for (h in start until end) for (r in relationVec.indices) {
                        val query = arrayAdd(entityVec[h], relationVec[r])
                        for (t in entityVec.indices) if (euc.d(entityVec[t], query) < score) {
                            local.add(Triple(id2entity.getValue(h), id2relation.getValue(r), id2entity.getValue(t)))
                        }
                    }
                }
            }
        }
        return results.flatMap { it }
    }

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     */
    override fun predictTail0(head: String, relation: String): Map<String, Double> = tailScores(head, relation).ranked()

    internal override fun tailScores(head: String, relation: String): CandidateScores {
        val query = arrayAdd(entityVec[entity2id.getValue(head)], relationVec[relation2id.getValue(relation)])
        return candidateScores(true, query.size) { euc.d(query, entityVec[it]) }
    }

    override fun prepare(entities: List<String>, relations: List<String>, triples: List<Triple<String, String, String>>): TransE {
        prepareGraph(entities, relations, triples)
        return this
    }

    override fun run() {
        logger.info { "Start Initializing" }
        val timeElapsed = measureTimeMillis {
            relationVec = Array(relationNum) { DoubleArray(n) }
            entityVec = Array(entityNum) { DoubleArray(n) }
            runBlocking {
                launch(Dispatchers.Default) {
                    relationVec.forEach {
                        for (ii in 0 until n) {
                            it[ii] = randn(0.0, nInvert, -sixInvertNSqrt, sixInvertNSqrt)
                        }
                        norm(it)
                    }
                    logger.info { "Relations initialization is finished." }
                }
                for (i in 0 until (entityNum / initbatch) + 1) {
                    launch(Dispatchers.Default) {
                        for (j in i * initbatch until (i + 1) * initbatch) {
                            if (j >= entityNum) break
                            val eV = entityVec[j]
                            for (ii in 0 until n) {
                                eV[ii] = randn(0.0, nInvert, -sixInvertNSqrt, sixInvertNSqrt)
                            }
                            norm(eV)
                        }
                    }
                }
            }
        }
        logger.info { "End Initializing (${timeElapsed}ms)" }
        bfgs()
    }

    private fun bfgs() {
        trainInParallel(0) { h, r, t, j, replaceTail, _ ->
            val nh = if (replaceTail) h else j
            val nt = if (replaceTail) j else t
            val loss = trainKb(h, t, r, nh, nt, r)
            norm(relationVec[r])
            norm(entityVec[h])
            norm(entityVec[t])
            norm(entityVec[j])
            loss
        }
    }

    private fun calcSum(e1: Int, e2: Int, rel: Int): Double {
        var sum = 0.0
        val e2Vec = entityVec[e2]
        val e1Vec = entityVec[e1]
        val relVec = relationVec[rel]
        if (l1Flag) {
            for (ii in 0 until n)
                sum += Math.abs(e2Vec[ii] - e1Vec[ii] - relVec[ii])
        } else {
            for (ii in 0 until n)
                sum += (e2Vec[ii] - e1Vec[ii] - relVec[ii]).let { it * it }
        }
        return sum
    }

    private fun gradient(e1A: Int, e2A: Int, relA: Int, e1B: Int, e2B: Int, relB: Int) {
        val e2AVec = entityVec[e2A]
        val e1AVec = entityVec[e1A]
        val relAVec = relationVec[relA]
        val e2BVec = entityVec[e2B]
        val e1BVec = entityVec[e1B]
        val relBVec = relationVec[relB]
        val e2ATmp = entityVec[e2A]
        val e1ATmp = entityVec[e1A]
        val relATmp = relationVec[relA]
        val e2BTmp = entityVec[e2B]
        val e1BTmp = entityVec[e1B]
        val relBTmp = relationVec[relB]

        for (ii in 0 until n) {
            var x = 2.0 * (e2AVec[ii] - e1AVec[ii] - relAVec[ii])
            if (l1Flag)
                if (x > 0)
                    x = 1.0
                else
                    x = -1.0
            var negative = 2.0 * (e2BVec[ii] - e1BVec[ii] - relBVec[ii])
            if (l1Flag) negative = if (negative > 0) 1.0 else -1.0
            relATmp[ii] -= -1.0 * rate * x
            e1ATmp[ii] -= -1.0 * rate * x
            e2ATmp[ii] += -1.0 * rate * x
            x = negative
            relBTmp[ii] -= rate * x
            e1BTmp[ii] -= rate * x
            e2BTmp[ii] += rate * x
        }
    }

    private fun trainKb(e1A: Int, e2A: Int, relA: Int, e1B: Int, e2B: Int, relB: Int): Double {
        val sum1 = calcSum(e1A, e2A, relA)
        val sum2 = calcSum(e1B, e2B, relB)
        if (sum1 + margin > sum2) {
            gradient(e1A, e2A, relA, e1B, e2B, relB)
            return margin + sum1 - sum2
        }
        return 0.0
    }

    /**
     * 学習したベクトルをファイルに保存する.
     * @param fileName 保存するファイル名.
     */
    override fun saveVectors(fileName: String) {
        val oos = ObjectOutputStream(FileOutputStream(fileName))
        oos.writeObject(entityVec)
        oos.writeObject(relationVec)
        oos.writeObject(id2entity)
        oos.writeObject(id2relation)
        oos.writeObject(entity2id)
        oos.writeObject(relation2id)
        oos.close()
    }

    /**
     * 学習済みベクトルを読み込む.
     */
    override fun loadVectors(fileName: String) {
        val oos = ObjectInputStream(FileInputStream(fileName))
        var x = oos.readObject()
        when (x) {
            is Array<*> -> entityVec = x as Array<DoubleArray>
        }
        x = oos.readObject()
        when (x) {
            is Array<*> -> relationVec = x as Array<DoubleArray>
        }
        x = oos.readObject()
        when (x) {
            is MutableMap<*, *> -> id2entity = x as MutableMap<Int, String>
        }
        x = oos.readObject()
        when (x) {
            is MutableMap<*, *> -> id2relation = x as MutableMap<Int, String>
        }
        x = oos.readObject()
        when (x) {
            is MutableMap<*, *> -> entity2id = x as MutableMap<String, Int>
        }
        x = oos.readObject()
        when (x) {
            is MutableMap<*, *> -> relation2id = x as MutableMap<String, Int>
        }
        oos.close()
        restoreGraphMetadata()
    }
}
