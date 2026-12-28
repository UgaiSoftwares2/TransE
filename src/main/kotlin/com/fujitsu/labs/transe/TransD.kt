package com.fujitsu.labs.transe

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.ObjectInputStream
import java.io.ObjectOutputStream

/**
 * TransRを用いた学習、予測を行うクラス.
 * @author ugai@fujitsu.com
 */
class TransD : Embedding {
    private var entityTransVec: Array<DoubleArray> = arrayOf()
    private var relationTransVec: Array<DoubleArray> = arrayOf()

    /**
     * Dimension of Relation (Dimension of Entity is n)
     */
    private var m: Int = 0

    constructor(fileName: String) : super(fileName) {
        m = n
    }

    constructor() : super() {
        m = n
    }

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     */
    override fun predictTail0(
        head: String,
        relation: String,
    ): Map<String, Double> = tailScores(head, relation).ranked()

    internal override fun tailScores(
        head: String,
        relation: String,
        parallelism: Int,
    ): CandidateScores {
        val r = relation2id.getValue(relation)
        val query = arrayAdd(project(entity2id.getValue(head), r), relationVec[r])
        return candidateScores(true, n, setOf(head, relation), parallelism = parallelism) { projectedDistance(query, it, r) }
    }

    /**
     * ヘッドとテールからリレーションを予測するメソッド.
     */
    override fun predictRelation0(
        head: String,
        tail: String,
    ): Map<String, Double> = relationScores(head, tail).ranked()

    internal override fun relationScores(
        head: String,
        tail: String,
        parallelism: Int,
    ): CandidateScores {
        val h = entity2id.getValue(head)
        val t = entity2id.getValue(tail)
        val headVector = entityVec[h]
        val tailVector = entityVec[t]
        val headDot = projectionDot(h)
        val tailDot = projectionDot(t)
        return candidateScoresWithWorker(false, n, parallelism = parallelism) {
            val difference = DoubleArray(m)
            val scorer: (Int) -> Double = { r ->
                val direction = relationTransVec[r]
                for (i in difference.indices) {
                    val projectedHead = headVector[i] + headDot * direction[i]
                    val projectedTail = tailVector[i] + tailDot * direction[i]
                    difference[i] = projectedTail - projectedHead
                }
                euc.d(difference, relationVec[r])
            }
            scorer
        }
    }

    /**
     * リレーションとテールからヘッドを予測するメソッド.
     */
    override fun predictHead0(
        relation: String,
        tail: String,
    ): Map<String, Double> = headScores(relation, tail).ranked()

    internal override fun headScores(
        relation: String,
        tail: String,
        parallelism: Int,
    ): CandidateScores {
        val r = relation2id.getValue(relation)
        val query = arraySub(project(entity2id.getValue(tail), r), relationVec[r])
        return candidateScores(true, n, setOf(tail, relation), parallelism = parallelism) { projectedDistance(query, it, r) }
    }

    /**
     * 3つ組がナレッジグラフに含まれていそうかどうか予測する
     */
    override fun classify(
        head: String,
        relation: String,
        tail: String,
        score: Double,
    ): Boolean {
        val relationId = relation2id[relation]!!
        val relTransVec = relationTransVec[relationId]
        val headVec = entityVec[entity2id[head]!!]
        val tailVec = entityVec[entity2id[tail]!!]
        val headTransVec = entityTransVec[entity2id[head]!!]
        val tailTransVec = entityTransVec[entity2id[tail]!!]
        val tmp1 = DoubleArray(m)
        val tmp2 = DoubleArray(m)
        var ee1 = 0.0
        var ee2 = 0.0
        for (ii in 0 until n) {
            ee1 += headTransVec[ii] * headVec[ii]
            ee2 += tailTransVec[ii] * tailVec[ii]
        }
        for (ii in 0 until m) {
            tmp1[ii] = ee1 * relTransVec[ii]
            tmp2[ii] = ee2 * relTransVec[ii]
            if (ii < n) {
                tmp1[ii] += headVec[ii]
                tmp2[ii] += tailVec[ii]
            }
        }
        return (euc.d(tmp2, arrayAdd(tmp1, relationVec[relation2id[relation]!!])) < score)
    }

    private fun projectionDot(entity: Int): Double {
        val vector = entityVec[entity]
        val direction = entityTransVec[entity]
        var sum = 0.0
        for (i in vector.indices) sum += vector[i] * direction[i]
        return sum
    }

    private fun project(
        entity: Int,
        relation: Int,
    ): DoubleArray {
        val vector = entityVec[entity]
        val projection = relationTransVec[relation]
        val dot = projectionDot(entity)
        return DoubleArray(m) { i -> vector[i] + dot * projection[i] }
    }

    private fun projectedDistance(
        query: DoubleArray,
        entity: Int,
        relation: Int,
    ): Double {
        val vector = entityVec[entity]
        val projection = relationTransVec[relation]
        val dot = projectionDot(entity)
        var squared = 0.0
        for (i in query.indices) {
            val delta = query[i] - (vector[i] + dot * projection[i])
            squared += delta * delta
        }
        return kotlin.math.sqrt(squared)
    }

    override fun prepare(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): TransD {
        prepareGraph(entities, relations, triples)
        return this
    }

    private fun calcSum(
        e1: Int,
        e2: Int,
        rel: Int,
        tmp1: DoubleArray,
        tmp2: DoubleArray,
    ): Triple<Double, Double, Double> {
        var sum = 0.0
        var ee1 = 0.0
        var ee2 = 0.0
        for (ii in 0 until n) {
            ee1 += entityTransVec[e1][ii] * entityVec[e1][ii]
            ee2 += entityTransVec[e2][ii] * entityVec[e2][ii]
        }
        for (ii in 0 until m) {
            tmp1[ii] = ee1 * relationTransVec[rel][ii]
            tmp2[ii] = ee2 * relationTransVec[rel][ii]
            if (ii < n) {
                tmp1[ii] += entityVec[e1][ii]
                tmp2[ii] += entityVec[e2][ii]
            }
            sum += Math.abs(tmp1[ii] + relationVec[rel][ii] - tmp2[ii])
        }
        return Triple(sum, ee1, ee2)
    }

    private fun norm(
        con: DoubleArray,
        dimension: Int,
    ) {
        var x = 0.0
        for (ii in 0 until dimension) {
            x += con[ii] * con[ii]
        }
        x = Math.sqrt(x)
        if (x > 1) {
            for (ii in 0 until dimension) {
                con[ii] /= x
            }
        }
    }

    private fun norm(
        con: DoubleArray,
        conTrans: DoubleArray,
        relTrans: DoubleArray,
    ) {
        var x = 0.0
        var ee = 0.0
        var tmp1 = 0.0
        for (i in 0 until n) {
            ee += con[i] * conTrans[i]
        }
        for (i in 0 until m) {
            var tmp = ee * relTrans[i]
            if (i < n) {
                tmp = tmp + con[i]
            }
            x += tmp * tmp
            tmp1 += tmp * 2 * relTrans[i]
        }
        if (x > 1) {
            var lambda = 1.0
            for (i in 0 until m) {
                var tmp = ee * relTrans[i]
                if (i < n) {
                    tmp = tmp + con[i]
                }
                tmp = tmp + tmp
                relTrans[i] -= rate * lambda * tmp * ee
                if (i < n) {
                    con[i] -= rate * lambda * tmp
                }
            }
            for (i in 0 until n) {
                con[i] -= rate * lambda * tmp1 * conTrans[i]
                conTrans[i] -= rate * lambda * tmp1 * con[i]
            }
        }
    }

    fun norm(
        h: Int,
        t: Int,
        r: Int,
        j: Int,
    ) {
        norm(relationVec[r], m)
        norm(entityVec[h], n)
        norm(entityVec[t], n)
        norm(entityVec[j], n)
        norm(entityVec[h], entityTransVec[h], relationTransVec[r])
        norm(entityVec[t], entityTransVec[t], relationTransVec[r])
        norm(entityVec[j], entityTransVec[j], relationTransVec[r])
    }

    override fun run() {
        relationVec = Array(relationNum) { DoubleArray(m) }
        entityVec = Array(entityNum) { DoubleArray(n) }
        relationTransVec = Array(relationNum) { DoubleArray(m) }
        entityTransVec = Array(entityNum) { DoubleArray(n) }
        runBlocking {
            launch(Dispatchers.Default) {
                for (j in 0 until relationNum) {
                    val rV = relationVec[j]
                    val rtV = relationTransVec[j]
                    for (ii in 0 until m) {
                        rV[ii] = randn(0.0, 1.0 / m.toDouble(), -1.0, 1.0)
                        rtV[ii] = randn(0.0, 1.0 / m.toDouble(), -1.0, 1.0)
                    }
                    norm(rtV, m)
                }
            }
            for (i in 0 until (entityNum / initbatch) + 1) {
                launch(Dispatchers.Default) {
                    for (j in i * initbatch until (i + 1) * initbatch) {
                        if (j >= entityNum) break
                        val eV = entityVec[j]
                        val etV = entityTransVec[j]
                        for (ii in 0 until n) {
                            eV[ii] = randn(0.0, nInvert, -sixInvertNSqrt, sixInvertNSqrt)
                            etV[ii] = randn(0.0, nInvert, -sixInvertNSqrt, sixInvertNSqrt)
                        }
                        norm(eV, n)
                        norm(etV, n)
                    }
                }
            }
        }
        bfgs()
    }

    private fun bfgs() {
        trainInParallel(m) { h, r, t, j, replaceTail, scratch ->
            val nh = if (replaceTail) h else j
            val nt = if (replaceTail) j else t
            val loss = trainKb(h, t, r, nh, nt, r, scratch)
            norm(h, t, r, j)
            loss
        }
    }

    private fun gradient(
        e1A: Int,
        e2A: Int,
        relA: Int,
        belta: Int,
        same: Int,
        tmp1: DoubleArray,
        tmp2: DoubleArray,
        e1: Double,
        e2: Double,
    ) {
        var s = 0.0
        for (ii in 0 until m) {
            var x = tmp2[ii] - tmp1[ii] - relationVec[relA][ii]
            if (x > 0) x = belta * rate else x = -belta * rate
            s += x * relationTransVec[relA][ii]
            relationTransVec[relA][ii] -= same * x * e1
            relationTransVec[relA][ii] += same * x * e2
            relationVec[relA][ii] -= same * x
            if (ii < n) {
                entityVec[e1A][ii] -= same * x
                entityVec[e2A][ii] += same * x
            }
        }
        s = s * same
        for (ii in 0 until n) {
            entityVec[e1A][ii] -= s * entityTransVec[e1A][ii]
            entityTransVec[e1A][ii] -= s * entityVec[e1A][ii]
            entityVec[e2A][ii] += s * entityTransVec[e2A][ii]
            entityTransVec[e2A][ii] += s * entityVec[e2A][ii]
        }
    }

    private fun trainKb(
        e1_a: Int,
        e2_a: Int,
        rel_a: Int,
        e1_b: Int,
        e2_b: Int,
        rel_b: Int,
        tmp: Array<DoubleArray>,
    ): Double {
        val sum1 = calcSum(e1_a, e2_a, rel_a, tmp[0], tmp[1])
        val sum2 = calcSum(e1_b, e2_b, rel_b, tmp[2], tmp[3])
        if (sum1.first + margin > sum2.first) {
            gradient(e1_a, e2_a, rel_a, -1, 1, tmp[0], tmp[1], sum1.second, sum1.third)
            gradient(e1_b, e2_b, rel_b, 1, 1, tmp[2], tmp[3], sum2.second, sum2.third)
            return margin + sum1.first - sum2.first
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
        oos.writeObject(entityTransVec)
        oos.writeObject(relationTransVec)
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
            is Array<*> -> entityTransVec = x as Array<DoubleArray>
        }
        x = oos.readObject()
        when (x) {
            is Array<*> -> relationTransVec = x as Array<DoubleArray>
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
