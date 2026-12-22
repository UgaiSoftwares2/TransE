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
class TransR : Embedding {
    private val logger = KotlinLogging.logger {}

    private var trainer: FastProjectedTrainer? = null
    private var a: Array<Array<DoubleArray>> = arrayOf()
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
        return rankProjectedCandidates(id2entity, parallel = true) { euc.d(query, project(it, r)) }
            .filterKeys { it != head && it != relation }
    }

    override fun predictHead0(relation: String, tail: String): Map<String, Double> {
        val r = relation2id.getValue(relation)
        val query = arraySub(project(entity2id.getValue(tail), r), relationVec[r])
        return rankProjectedCandidates(id2entity, parallel = true) { euc.d(query, project(it, r)) }
            .filterKeys { it != tail && it != relation }
    }

    override fun predictRelation0(head: String, tail: String): Map<String, Double> {
        val h = entity2id.getValue(head)
        val t = entity2id.getValue(tail)
        return rankProjectedCandidates(id2relation, parallel = true) { r ->
            euc.d(arraySub(project(t, r), project(h, r)), relationVec[r])
        }
    }

    override fun classify(head: String, relation: String, tail: String, score: Double): Boolean {
        val r = relation2id.getValue(relation)
        return euc.d(arrayAdd(project(entity2id.getValue(head), r), relationVec[r]), project(entity2id.getValue(tail), r)) < score
    }

    private fun project(entity: Int, relation: Int): DoubleArray {
        val vector = entityVec[entity]
        val matrix = a[relation]
        val result = DoubleArray(relationVec[relation].size)
        for (j in vector.indices) {
            val weight = vector[j]
            val row = matrix[j]
            for (i in result.indices) result[i] += weight * row[i]
        }
        return result
    }

    override fun prepare(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): TransR {
        val indexed = prepareFastGraph(entities, relations, triples)
        a = emptyArray()
        trainer = FastProjectedTrainer(FastProjectedTrainer.Model.TRANSR, entityNum, relationNum, indexed, n, m, rate, margin, method != 0)
        return this
    }

    override fun run() {
        val training = requireNotNull(trainer) { "Prepare the training graph before running TransR" }
        res = 0.0
        training.run(nepoch, nbatches, threads) { epoch, loss ->
            res = loss
            logger.info { "epoch:$epoch $res" }
        }
        entityVec = training.entityVectors()
        relationVec = training.relationVectors()
        a = training.relationMatrices()
        clearEmbeddingTrees()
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
        entityNum = entityVec.size
        relationNum = relationVec.size
        entities = List(entityNum) { id2entity.getValue(it) }
        relations = List(relationNum) { id2relation.getValue(it) }
        trainer = null
        clearEmbeddingTrees()
    }
}
