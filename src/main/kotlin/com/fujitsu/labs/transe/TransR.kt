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
class TransR : Embedding {

    private var a: Array<Array<DoubleArray>> = arrayOf()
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
    override fun predictTail0(head: String, relation: String): Map<String, Double> = tailScores(head, relation).ranked()

    internal override fun tailScores(head: String, relation: String): CandidateScores {
        val r = relation2id.getValue(relation)
        val query = arrayAdd(project(entity2id.getValue(head), r), relationVec[r])
        return candidateScores(true, n * m, setOf(head, relation)) { projectedDistance(query, it, r) }
    }

    /**
     * ヘッドとテールからリレーションを予測するメソッド.
     */
    override fun predictRelation0(head: String, tail: String): Map<String, Double> = relationScores(head, tail).ranked()

    internal override fun relationScores(head: String, tail: String): CandidateScores {
        val h = entity2id.getValue(head)
        val t = entity2id.getValue(tail)
        return candidateScores(false, n * m) { r -> euc.d(arraySub(project(t, r), project(h, r)), relationVec[r]) }
    }

    /**
     * リレーションとテールからヘッドを予測するメソッド.
     */
    override fun predictHead0(relation: String, tail: String): Map<String, Double> = headScores(relation, tail).ranked()

    internal override fun headScores(relation: String, tail: String): CandidateScores {
        val r = relation2id.getValue(relation)
        val query = arraySub(project(entity2id.getValue(tail), r), relationVec[r])
        return candidateScores(true, n * m, setOf(tail, relation)) { projectedDistance(query, it, r) }
    }

    /**
     * 3つ組がナレッジグラフに含まれていそうかどうか予測する
     */
    override fun classify(head: String, relation: String, tail: String, score: Double): Boolean {
        val e1Vec = DoubleArray(m)
        val e2Vec = DoubleArray(m)
        val relationId = relation2id[relation]!!
        val aRelationId = a[relationId]
        val headVec = entityVec[entity2id[head]!!]
        val tailVec = entityVec[entity2id[tail]!!]
        for (ii in 0 until m) {
            for (jj in 0 until n) {
                e1Vec[ii] += aRelationId[jj][ii] * headVec[jj]
                e2Vec[ii] += aRelationId[jj][ii] * tailVec[jj]
            }
        }
        return (euc.d(e2Vec, arrayAdd(e1Vec, relationVec[relation2id[relation]!!])) < score)
    }

    private fun projectedCoordinate(entity: DoubleArray, matrix: Array<DoubleArray>, coordinate: Int): Double {
        var sum = 0.0
        for (i in entity.indices) sum += matrix[i][coordinate] * entity[i]
        return sum
    }

    private fun project(entity: Int, relation: Int): DoubleArray =
        DoubleArray(m) { projectedCoordinate(entityVec[entity], a[relation], it) }

    private fun projectedDistance(query: DoubleArray, entity: Int, relation: Int): Double {
        val vector = entityVec[entity]
        val matrix = a[relation]
        var squared = 0.0
        for (i in query.indices) {
            val delta = query[i] - projectedCoordinate(vector, matrix, i)
            squared += delta * delta
        }
        return kotlin.math.sqrt(squared)
    }

    override fun prepare(entities: List<String>, relations: List<String>, triples: List<Triple<String, String, String>>): TransR {
        prepareGraph(entities, relations, triples)
        return this
    }

    private fun calcSum(e1: Int, e2: Int, rel: Int, e1Vec: DoubleArray, e2Vec: DoubleArray): Double {
        e1Vec.fill(0.0)
        e2Vec.fill(0.0)
        val e1eVec = entityVec[e1]
        val e2eVec = entityVec[e2]
        val relrVec = relationVec[rel]
        val relA = a[rel]
        for (jj in 0 until n) {
            val row = relA[jj]
            val headValue = e1eVec[jj]
            val tailValue = e2eVec[jj]
            for (ii in 0 until m) {
                e1Vec[ii] += row[ii] * headValue
                e2Vec[ii] += row[ii] * tailValue
            }
        }
        var sum = 0.0
        if (l1Flag)
            for (ii in 0 until m)
                sum += Math.abs(e2Vec[ii] - e1Vec[ii] - relrVec[ii])
        else
            for (ii in 0 until m)
                sum += sqr(e2Vec[ii] - e1Vec[ii] - relrVec[ii])
        return sum
    }

    override fun run() {
        relationVec = Array(relationNum) { DoubleArray(m) }
        entityVec = Array(entityNum) { DoubleArray(n) }
        a = Array(relationNum) { Array(n) { DoubleArray(m) } }
        runBlocking {
            launch(Dispatchers.Default) {
                a.forEach { matrix ->
                    matrix.forEachIndexed { jj, array ->
                        for (ii in 0 until m) {
                            if (ii == jj)
                                array[ii] = 1.0
                            else
                                array[ii] = 0.0
                        }
                    }
                }
            }
            launch(Dispatchers.Default) {
                relationVec.forEach {
                    for (ii in 0 until m)
                        it[ii] = randn(0.0, 1.0 / m.toDouble(), -1.0, 1.0)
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
                        norm(eV)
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
            norm(relationVec[r])
            norm(entityVec[h])
            norm(entityVec[t])
            norm(entityVec[j])
            norm(entityVec[h], a[r], scratch[0])
            norm(entityVec[t], a[r], scratch[0])
            norm(entityVec[j], a[r], scratch[0])
            loss
        }
    }

    private fun gradient(e1A: Int, e2A: Int, relA: Int, e1B: Int, e2B: Int, relB: Int, tmp1: DoubleArray, tmp2: DoubleArray, tmp3: DoubleArray, tmp4: DoubleArray) {
        gradientOne(e1A, e2A, relA, -1, tmp1, tmp2)
        gradientOne(e1B, e2B, relB, 1, tmp3, tmp4)
    }

    private fun trainKb(e1_a: Int, e2_a: Int, rel_a: Int, e1_b: Int, e2_b: Int, rel_b: Int, scratch: Array<DoubleArray>): Double {
        val sum1 = calcSum(e1_a, e2_a, rel_a, scratch[0], scratch[1])
        val sum2 = calcSum(e1_b, e2_b, rel_b, scratch[2], scratch[3])
        if (sum1 + margin > sum2) {
            gradient(e1_a, e2_a, rel_a, e1_b, e2_b, rel_b, scratch[0], scratch[1], scratch[2], scratch[3])
            return margin + sum1 - sum2
        }
        return 0.0
    }

    private fun gradientOne(e1: Int, e2: Int, rel: Int, belta: Int, tmp1Vec: DoubleArray, tmp2Vec: DoubleArray) {
        val e1Vec = entityVec[e1]
        val e2Vec = entityVec[e2]
        val relVec = relationVec[rel]
        val e1Tmp = entityVec[e1]
        val e2Tmp = entityVec[e2]
        val relTmp = relationVec[rel]
        val relA = a[rel]
        val relATmp = a[rel]
        for (ii in 0 until m) {
            var x = 2 * (tmp2Vec[ii] - tmp1Vec[ii] - relVec[ii])
            if (l1Flag) x = if (x > 0) 1.0 else -1.0
            for (jj in 0 until n) {
                relATmp[jj][ii] -= belta * rate * x * (e1Vec[jj] - e2Vec[jj])
                e1Tmp[jj] -= belta * rate * x * relA[jj][ii]
                e2Tmp[jj] += belta * rate * x * relA[jj][ii]
            }
            relTmp[ii] -= belta * rate * x
        }
    }

    private fun norm(a: DoubleArray, aa: Array<DoubleArray>, projected: DoubleArray) {
        val lambda = 1.0
        while (true) {
            projected.fill(0.0)
            for (jj in 0 until n) {
                val row = aa[jj]
                val value = a[jj]
                for (ii in 0 until m) projected[ii] += row[ii] * value
            }
            var x = 0.0
            for (value in projected) x += value * value
            if (x > 1) {
                for (ii in 0 until m) {
                    var tmp = 0.0
                    for (jj in 0 until n)
                        tmp += aa[jj][ii] * a[jj]
                    tmp *= 2.0
                    for (jj in 0 until n) {
                        aa[jj][ii] -= rate * lambda * tmp * a[jj]
                        a[jj] -= rate * lambda * tmp * aa[jj][ii]
                    }
                }
            } else
                break
        }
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
            is Array<*> -> a = x as Array<Array<DoubleArray>>
        }
        oos.close()
        restoreGraphMetadata()
    }
}
