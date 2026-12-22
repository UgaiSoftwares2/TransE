/*
 * To change this license header, choose License Headers in Project Properties.
 * To change this template file, choose Tools | Templates
 * and open the template in the editor.
 */
package com.fujitsu.labs.transe

import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import mu.KotlinLogging
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.ObjectInputStream
import java.io.ObjectOutputStream

/**
 * TransEを用いた学習、予測を行うクラス.
 * @author ugai@fujitsu.com
 */
class TransE : Embedding {
    private val logger = KotlinLogging.logger {}

    private var trainer: FastTransETrainer? = null

    constructor(fileName: String) : super(fileName)
    constructor() : super()

    /**
     * ヘッドとテールからリレーションを予測するメソッド.
     */
    override fun predictRelation0(
        head: String,
        tail: String,
    ): Map<String, Double> {
        val vecAA = entityVec[entity2id[head]!!]
        val vecRR = entityVec[entity2id[tail]!!]
        val vecCC = arraySub(vecRR, vecAA)
        //    val r = Tail - Head
        return rank(vecCC, relationVec, id2relation)
    }

    /**
     * リレーションとテールからヘッドを予測するメソッド.
     */
    override fun predictHead0(
        relation: String,
        tail: String,
    ): Map<String, Double> {
        val vecAA = relationVec[relation2id[relation]!!]
        val vecRR = entityVec[entity2id[tail]!!]
        val vecCC = arraySub(vecRR, vecAA)
        //    val r = Tail - Head
        return rank(vecCC, entityVec, id2entity)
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
        val vecH = entityVec[entity2id[head]!!]
        val vecR = relationVec[relation2id[relation]!!]
        val vecT = entityVec[entity2id[tail]!!]
        val distance = l1Distance(vecT, arrayAdd(vecH, vecR))
        logger.debug { "Distance: $distance" }
        return (distance < score)
    }

    /**
     * scoreより近いものでナレッジグラフを作成する
     */
    fun constructKG(score: Double): List<Triple<String, String, String>> {
        val ret: MutableList<Triple<String, String, String>> = mutableListOf()
        runBlocking {
            entityVec.forEachIndexed { indexH, vecH ->
                launch(predictionDispatcher) {
                    relationVec.forEachIndexed { indexR, vecR ->
                        val translated = arrayAdd(vecH, vecR)
                        entityVec.forEachIndexed { indexT, vecT ->
                            val distance = l1Distance(vecT, translated)
                            if (distance < score) {
                                logger.debug { "Distance: $distance" }
                                synchronized(ret) {
                                    ret.add(Triple(id2entity[indexH]!!, id2relation[indexR]!!, id2entity[indexT]!!))
                                }
                            }
                        }
                    }
                }
            }
        }
        return (ret)
    }

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     */
    override fun predictTail0(
        head: String,
        relation: String,
    ): Map<String, Double> {
        val vecA = entityVec[entity2id[head]!!]
        val vecR1 = relationVec[relation2id[relation]!!]
        //    val r = vecA + vecR1
        val vecC = arrayAdd(vecA, vecR1)
        return rank(vecC, entityVec, id2entity)
    }

    override fun prepare(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): TransE {
        val entityNames = entities.distinct()
        val relationNames = relations.distinct()
        val entityIds = entityNames.withIndex().associate { it.value to it.index }
        val relationIds = relationNames.withIndex().associate { it.value to it.index }
        val indexed = triples.distinct().map { (head, tail, relation) ->
            FastTransETrainer.TrainingTriple(
                requireNotNull(entityIds[head]) { "Unknown training entity: $head" },
                requireNotNull(relationIds[relation]) { "Unknown training relation: $relation" },
                requireNotNull(entityIds[tail]) { "Unknown training entity: $tail" },
            )
        }
        val training = FastTransETrainer(entityNames.size, relationNames.size, indexed, n, rate, margin, method != 0)
        this.entities = entityNames
        this.relations = relationNames
        entityNum = entityNames.size
        relationNum = relationNames.size
        entity2id = entityIds.toMutableMap()
        relation2id = relationIds.toMutableMap()
        id2entity = entityNames.withIndex().associate { it.index to it.value }.toMutableMap()
        id2relation = relationNames.withIndex().associate { it.index to it.value }.toMutableMap()
        entityVec = emptyArray()
        relationVec = emptyArray()
        clearEmbeddingTrees()
        trainer = training
        return this
    }

    override fun run() {
        val training = requireNotNull(trainer) { "Prepare the training graph before running TransE" }
        res = 0.0
        training.run(nepoch, nbatches, threads) { epoch, loss ->
            res = loss
            logger.info { "epoch:$epoch $res" }
        }
        entityVec = training.entityVectors()
        relationVec = training.relationVectors()
        clearEmbeddingTrees()
    }

    private fun rank(
        query: DoubleArray,
        vectors: Array<DoubleArray>,
        identifiers: Map<Int, String>,
    ): Map<String, Double> {
        val scores = DoubleArray(vectors.size) { l1Distance(query, vectors[it]) }
        return vectors.indices.sortedBy { scores[it] }.associate { identifiers.getValue(it) to scores[it] }
    }

    private fun l1Distance(
        a: DoubleArray,
        b: DoubleArray,
    ): Double {
        var sum = 0.0
        for (i in a.indices) {
            sum += kotlin.math.abs(a[i] - b[i])
        }
        return sum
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
        entityNum = entityVec.size
        relationNum = relationVec.size
        entities = List(entityNum) { id2entity.getValue(it) }
        relations = List(relationNum) { id2relation.getValue(it) }
        trainer = null
        clearEmbeddingTrees()
    }
}
