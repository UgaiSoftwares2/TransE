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
class TransH : Embedding {

    private var a: Array<DoubleArray> = arrayOf()

    constructor(fileName: String) : super(fileName)

    constructor() : super()

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     */
    override fun predictTail0(head: String, relation: String): Map<String, Double> = tailScores(head, relation).ranked()

    internal override fun tailScores(head: String, relation: String): CandidateScores {
        val r = relation2id.getValue(relation)
        val query = arrayAdd(project(entity2id.getValue(head), r), relationVec[r])
        return candidateScores(true, n, setOf(head, relation)) { projectedDistance(query, it, r) }
    }

    /**
     * ヘッドとテールからリレーションを予測するメソッド.
     */
    override fun predictRelation0(head: String, tail: String): Map<String, Double> = relationScores(head, tail).ranked()

    internal override fun relationScores(head: String, tail: String): CandidateScores {
        val h = entity2id.getValue(head)
        val t = entity2id.getValue(tail)
        return candidateScores(false, n) { r -> euc.d(arraySub(project(t, r), project(h, r)), relationVec[r]) }
    }

    /**
     * リレーションとテールからヘッドを予測するメソッド.
     */
    override fun predictHead0(relation: String, tail: String): Map<String, Double> = headScores(relation, tail).ranked()

    internal override fun headScores(relation: String, tail: String): CandidateScores {
        val r = relation2id.getValue(relation)
        val query = arraySub(project(entity2id.getValue(tail), r), relationVec[r])
        return candidateScores(true, n, setOf(tail, relation)) { projectedDistance(query, it, r) }
    }

    /**
     * 3つ組がナレッジグラフに含まれていそうかどうか予測する
     */
    override fun classify(head: String, relation: String, tail: String, score: Double): Boolean {
        val e1Vec = DoubleArray(n)
        val e2Vec = DoubleArray(n)
        val relationId = relation2id[relation]!!
        val aRelationId = a[relationId]
        val headVec = entityVec[entity2id[head]!!]
        val tailVec = entityVec[entity2id[tail]!!]
        var tmp1 = 0.0
        var tmp2 = 0.0
        for (jj in 0 until n) {
            tmp1 += aRelationId[jj] * headVec[jj]
            tmp2 += aRelationId[jj] * tailVec[jj]
        }
        for (ii in 0 until n) {
            e1Vec[ii] += headVec[ii] - tmp1 * aRelationId[ii]
            e2Vec[ii] += tailVec[ii] - tmp2 * aRelationId[ii]
        }
        return (euc.d(e2Vec, arrayAdd(e1Vec, relationVec[relation2id[relation]!!])) < score)
    }

    private fun projectionDot(entity: Int, relation: Int): Double {
        val vector = entityVec[entity]
        val direction = a[relation]
        var sum = 0.0
        for (i in vector.indices) sum += vector[i] * direction[i]
        return sum
    }

    private fun project(entity: Int, relation: Int): DoubleArray {
        val vector = entityVec[entity]
        val projection = a[relation]
        val dot = projectionDot(entity, relation)
        return DoubleArray(n) { i -> vector[i] - dot * projection[i] }
    }

    private fun projectedDistance(query: DoubleArray, entity: Int, relation: Int): Double {
        val vector = entityVec[entity]
        val projection = a[relation]
        val dot = projectionDot(entity, relation)
        var squared = 0.0
        for (i in query.indices) {
            val delta = query[i] - (vector[i] - dot * projection[i])
            squared += delta * delta
        }
        return kotlin.math.sqrt(squared)
    }

    override fun prepare(entities: List<String>, relations: List<String>, triples: List<Triple<String, String, String>>): TransH {
        prepareGraph(entities, relations, triples)
        return this
    }

    private fun calcSum(e1: Int, e2: Int, rel: Int): Double {
        var tmp1 = 0.0
        var tmp2 = 0.0
        for (jj in 0 until n) {
            tmp1 += a[rel][jj] * entityVec[e1][jj]
            tmp2 += a[rel][jj] * entityVec[e2][jj]
        }
        var sum = 0.0
        for (ii in 0 until n) sum += Math.abs(entityVec[e2][ii] - tmp2 * a[rel][ii] - (entityVec[e1][ii] - tmp1 * a[rel][ii]) - relationVec[rel][ii])
        return sum
    }

    private fun norm2one(a: DoubleArray) {
        val x = vecLen(a)
        for (ii in a.indices)
            a[ii] /= x
    }

    override fun run() {
        relationVec = Array(relationNum) { DoubleArray(n) }
        entityVec = Array(entityNum) { DoubleArray(n) }
        a = Array(relationNum) { DoubleArray(n) }
        runBlocking {
            launch(Dispatchers.Default) {
                a.forEach {
                    for (j in 0 until n) it[j] = randn(0.0, nInvert, -1.0, 1.0)
                    norm2one(it)
                }
            }
            launch(Dispatchers.Default) {
                relationVec.forEach {
                    for (ii in 0 until n)
                        it[ii] = randn(0.0, nInvert, -1.0, 1.0)
                }
            }
            for (i in 0 until (entityNum / initbatch) + 1) {
                launch(Dispatchers.Default) {
                    for (j in i * initbatch until (i + 1) * initbatch) {
                        if (j >= entityNum) break
                        val eV = entityVec[j]
                        for (ii in 0 until n) {
                            eV[ii] = randn(0.0, nInvert, -sixInvertNSqrt, sixInvertNSqrt)
                        }
                    }
                }
            }
        }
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
            norm(entityVec[h], a[r])
            norm(entityVec[t], a[r])
            norm(entityVec[j], a[r])
            loss
        }
    }

    private fun gradient(e1A: Int, e2A: Int, relA: Int, e1B: Int, e2B: Int, relB: Int) {
        gradientOne(e1A, e2A, relA, -1)
        gradientOne(e1B, e2B, relB, 1)
    }

    private fun trainKb(e1_a: Int, e2_a: Int, rel_a: Int, e1_b: Int, e2_b: Int, rel_b: Int): Double {
        val sum1 = calcSum(e1_a, e2_a, rel_a)
        val sum2 = calcSum(e1_b, e2_b, rel_b)
        if (sum1 + margin > sum2) {
            gradient(e1_a, e2_a, rel_a, e1_b, e2_b, rel_b)
            return margin + sum1 - sum2
        }
        return 0.0
    }

    private fun gradientOne(e1: Int, e2: Int, rel: Int, belta: Int) {
        var tmp1 = 0.0
        var tmp2 = 0.0
        var sum_x = 0.0
        for (jj in 0 until n) {
            tmp1 += a[rel][jj] * entityVec[e1][jj]
            tmp2 += a[rel][jj] * entityVec[e2][jj]
        }
        for (ii in 0 until n) {
            var x = 2.0 * (entityVec[e2][ii] - tmp2 * a[rel][ii] - (entityVec[e1][ii] - tmp1 * a[rel][ii]) - relationVec[rel][ii])
            // for L1 distance function
            x = if (x > 0) 1.0 else -1.0
            sum_x += x * a[rel][ii]
            relationVec[rel][ii] -= belta * rate * x
            entityVec[e1][ii] -= belta * rate * x
            entityVec[e2][ii] += belta * rate * x
            a[rel][ii] += belta * rate * x * tmp1
            a[rel][ii] -= belta * rate * x * tmp2
        }
        for (ii in 0 until n) {
            a[rel][ii] += belta * rate * sum_x * entityVec[e1][ii]
            a[rel][ii] -= belta * rate * sum_x * entityVec[e2][ii]
        }

        norm(relationVec[rel])
        norm(entityVec[e1])
        norm(entityVec[e2])

        norm2one(a[rel])
        norm(relationVec[rel], a[rel])
    }

    private fun norm(a: DoubleArray, aa: DoubleArray) {
        norm2one(aa)
        var sum = 0.0
        while (true) {
            for (i in 0 until n) {
                sum += sqr(aa[i])
            }
            sum = Math.sqrt(sum)
            for (i in 0 until n) aa[i] /= sum
            var x = 0.0
            for (ii in 0 until n) {
                x += aa[ii] * a[ii]
            }
            if (x > 0.1) {
                for (ii in 0 until n) {
                    a[ii] -= rate * aa[ii]
                    aa[ii] -= rate * a[ii]
                }
            } else
                break
        }
        norm2one(aa)
    }

    private fun sqr(x: Double): Double {
        return x * x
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
        oos.writeObject(a)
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
        x = oos.readObject()
        when (x) {
            is Array<*> -> a = x as Array<DoubleArray>
        }
        oos.close()
        restoreGraphMetadata()
    }
}
