package com.fujitsu.labs.transe

import mu.KotlinLogging
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.ObjectInputStream
import java.io.ObjectOutputStream

/**
 * TransRを用いた学習、予測を行うクラス.
 * @author ugai@fujitsu.com
 */
class TransD : Embedding {
    private val logger = KotlinLogging.logger {}

    private var trainer: FastProjectedTrainer? = null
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

    override fun predictTail0(head: String, relation: String): Map<String, Double> {
        val r = relation2id.getValue(relation)
        val query = arrayAdd(project(entity2id.getValue(head), r), relationVec[r])
        return rankProjectedCandidates(id2entity) { euc.d(query, project(it, r)) }
            .filterKeys { it != head && it != relation }
    }

    override fun predictHead0(relation: String, tail: String): Map<String, Double> {
        val r = relation2id.getValue(relation)
        val query = arraySub(project(entity2id.getValue(tail), r), relationVec[r])
        return rankProjectedCandidates(id2entity) { euc.d(query, project(it, r)) }
            .filterKeys { it != tail && it != relation }
    }

    override fun predictRelation0(head: String, tail: String): Map<String, Double> {
        val h = entity2id.getValue(head)
        val t = entity2id.getValue(tail)
        return rankProjectedCandidates(id2relation) { r ->
            euc.d(arraySub(project(t, r), project(h, r)), relationVec[r])
        }
    }

    override fun classify(head: String, relation: String, tail: String, score: Double): Boolean {
        val r = relation2id.getValue(relation)
        return euc.d(arrayAdd(project(entity2id.getValue(head), r), relationVec[r]), project(entity2id.getValue(tail), r)) < score
    }

    private fun project(entity: Int, relation: Int): DoubleArray {
        val vector = entityVec[entity]
        val projection = entityTransVec[entity]
        val relationProjection = relationTransVec[relation]
        var component = 0.0
        for (i in vector.indices) component += vector[i] * projection[i]
        return DoubleArray(relationProjection.size) { i ->
            component * relationProjection[i] + if (i < vector.size) vector[i] else 0.0
        }
    }

    override fun prepare(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): TransD {
        val indexed = prepareFastGraph(entities, relations, triples)
        entityTransVec = emptyArray()
        relationTransVec = emptyArray()
        trainer = FastProjectedTrainer(FastProjectedTrainer.Model.TRANSD, entityNum, relationNum, indexed, n, m, rate, margin, method != 0)
        return this
    }

    override fun run() {
        val training = requireNotNull(trainer) { "Prepare the training graph before running TransD" }
        res = 0.0
        training.run(nepoch, nbatches, threads) { epoch, loss ->
            res = loss
            logger.info { "epoch:$epoch $res" }
        }
        entityVec = training.entityVectors()
        relationVec = training.relationVectors()
        entityTransVec = training.entityProjectionVectors()
        relationTransVec = training.relationProjectionVectors()
        clearEmbeddingTrees()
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
        entityNum = entityVec.size
        relationNum = relationVec.size
        entities = List(entityNum) { id2entity.getValue(it) }
        relations = List(relationNum) { id2relation.getValue(it) }
        trainer = null
        clearEmbeddingTrees()
    }
}
