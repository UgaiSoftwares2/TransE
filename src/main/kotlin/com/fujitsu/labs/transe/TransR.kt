package com.fujitsu.labs.transe

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import mu.KotlinLogging
import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.linalg.ops.transforms.Transforms
import java.io.EOFException
import java.io.FileInputStream
import java.io.IOException
import java.io.ObjectInputStream
import java.io.ObjectOutputStream
import java.util.BitSet
import java.util.Properties
import kotlin.math.abs
import kotlin.math.sign
import kotlin.math.sqrt

/**
 * TransRを用いた学習、予測を行うクラス.
 * @author ugai@fujitsu.com
 */
open class TransR : Embedding {
    private val logger = KotlinLogging.logger {}

    private val leftEntity: MutableMap<Int, MutableMap<Int, MutableList<Int>>> = mutableMapOf()
    private val rightEntity: MutableMap<Int, MutableMap<Int, MutableList<Int>>> = mutableMapOf()
    private var trainingEntities: Array<DoubleArray> = arrayOf()
    private var leftMean: MutableMap<Int, Double> = mutableMapOf()
    private var rightMean: MutableMap<Int, Double> = mutableMapOf()
    private var leftVar: MutableMap<Int, Double> = mutableMapOf()
    private var rightVar: MutableMap<Int, Double> = mutableMapOf()
    private var a: Array<Array<DoubleArray>> = arrayOf()
    private var m: Int = 0
    private val pretrainingProperties: Properties
    private var pretrainEpochs = 0
    private var batchSize: Int? = null
    protected val relationDimension: Int get() = m

    constructor(fileName: String) : this(Properties().apply { FileInputStream(fileName).use { load(it) } })

    constructor() : this(Properties().apply { ClassLoader.getSystemResourceAsStream("params.properties").use { load(it) } })

    private constructor(properties: Properties) : super(properties) {
        pretrainingProperties = properties
        loadParameters(properties)
    }

    private fun loadParameters(properties: Properties) {
        m = properties.getProperty("transr.relationDimension", n.toString()).toInt()
        pretrainEpochs = properties.getProperty("transr.pretrainEpochs", nepoch.toString()).toInt()
        batchSize = properties.getProperty("transr.batchSize")?.toInt()
        require(n > 0 && m > 0) { "Embedding dimensions must be positive" }
        require(nepoch >= 0 && pretrainEpochs >= 0) { "Epoch counts must be non-negative" }
        require(nbatches > 0 && (batchSize == null || batchSize!! > 0)) { "Batch count and size must be positive" }
        require(rate.isFinite() && rate > 0 && margin.isFinite() && margin >= 0) { "Invalid learning rate or margin" }
    }

    private var relationMatrixMap: Map<String, INDArray> = mapOf()

    protected open val vectorFormat: String = "TransR:1"

    override fun writeModelData(output: ObjectOutputStream) {
        output.writeObject(vectorFormat)
        output.writeObject(a)
    }

    @Suppress("UNCHECKED_CAST")
    override fun readModelData(
        input: ObjectInputStream,
        entities: Array<DoubleArray>,
        relations: Array<DoubleArray>,
    ) {
        val matrices =
            try {
                val format = input.readObject()
                if (format != vectorFormat) {
                    throw IOException("Unsupported TransR vector format: $format")
                }
                input.readObject() as? Array<Array<DoubleArray?>?>
                    ?: throw IOException("Invalid TransR projection matrices")
            } catch (e: EOFException) {
                throw IOException("TransR projection matrices are missing. Retrain and save the model again.", e)
            }

        val entityDimension = entities.firstOrNull()?.size ?: n
        val relationDimension = relations.firstOrNull()?.size ?: m
        if (entities.any { it.size != entityDimension } ||
            relations.any { it.size != relationDimension } ||
            matrices.size != relations.size ||
            matrices.any { matrix ->
                matrix == null || matrix.size != entityDimension || matrix.any { it == null || it.size != relationDimension }
            }
        ) {
            throw IOException("TransR projection matrix dimensions do not match the saved vectors")
        }

        a = matrices as Array<Array<DoubleArray>>
        relationMatrixMap = emptyMap()
    }

    fun getRelationMatrixMap(): Map<String, INDArray> {
        if (relationMatrixMap.isEmpty()) {
            relationMatrixMap = id2relation.asIterable().associate { it.value to Nd4j.create(a[it.key]) }.toMap()
        }
        return relationMatrixMap
    }

    /**
     * ヘッドとリレーションからテールを予測するメソッド.
     */
    override fun predictTail0(
        head: String,
        relation: String,
    ): Map<String, Double> {
        val entityMap = getEntityNdMap()
        val relationMap = getRelationNdMap()
        val erMatrix = getRelationMatrixMap()

        val vecA = entityMap[head]!!
        val vecR1 = relationMap[relation]!!
        val rMatrix = erMatrix[relation]!!
        //    val r = a*vecA + vecR1
        var vecC = vecA.mmul(rMatrix).add(vecR1)
        val map: MutableMap<String, Double> = mutableMapOf()
        runBlocking {
            entityMap.forEach {
                launch(Dispatchers.Default) {
                    val predict = distance(vecC, entityMap[it.key]!!.mmul(rMatrix))
                    synchronized(map) {
                        map[it.key] = predict
                    }
                }
            }
        }
        return map.toList().sortedBy { it.second }.associate { it.first to it.second }.toMap()
    }

    /**
     * ヘッドとテールからリレーションを予測するメソッド.
     */
    override fun predictRelation0(
        head: String,
        tail: String,
    ): Map<String, Double> {
        val entityMap = getEntityNdMap()
        val relationMap = getRelationNdMap()
        val erMatrix = getRelationMatrixMap()
        val vecA = entityMap[head]!!
        val vecR1 = entityMap[tail]!!
        //    val r = vecA + vecR1
        val vecC = vecR1.sub(vecA)
        val map: MutableMap<String, Double> = mutableMapOf()
        runBlocking {
            relationMap.forEach {
                launch(Dispatchers.Default) {
                    val predict = distance(vecC.mmul(erMatrix[it.key]), relationMap[it.key]!!)
                    synchronized(map) {
                        map[it.key] = predict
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
        val entityMap = getEntityNdMap()
        val relationMap = getRelationNdMap()
        val erMatrix = getRelationMatrixMap()
        val vecA = relationMap[relation]!!
        val vecR1 = entityMap[tail]!!
        val rMatrix = erMatrix[relation]!!
        //    val r = vecA + vecR1
        val vecC = vecR1.mmul(rMatrix).sub(vecA)
        val map: MutableMap<String, Double> = mutableMapOf()
        runBlocking {
            entityMap.forEach {
                launch(Dispatchers.Default) {
                    val predict = distance(vecC, entityMap[it.key]!!.mmul(rMatrix))
                    synchronized(map) {
                        map[it.key] = predict
                    }
                }
            }
        }
        return map.toList().sortedBy { it.second }.associate { it.first to it.second }.toMap()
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
        val entityMap = getEntityNdMap()
        val relationMap = getRelationNdMap()
        val vecH = entityMap[head]
        val vecR = relationMap[relation]
        val vecT = entityMap[tail]
        val relationMatrix = getRelationMatrixMap()[relation]
        return distance(vecH!!.mmul(relationMatrix).add(vecR), vecT!!.mmul(relationMatrix)) < score
    }

    override fun prepare(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): TransR {
        resetTrainingData()
        leftEntity.clear()
        rightEntity.clear()
        leftMean.clear()
        rightMean.clear()
        leftVar.clear()
        rightVar.clear()
        relationMatrixMap = emptyMap()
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
            if (!entity2num.containsKey(entity2id[triple.first])) {
                entity2num[entity2id[triple.first]!!] = 0
            }
            entity2num[entity2id[triple.first]!!] = entity2num[entity2id[triple.first]]!! + 1
            if (!entity2num.containsKey(entity2id[triple.second])) {
                entity2num[entity2id[triple.second]!!] = 0
            }
            entity2num[entity2id[triple.second]!!] = entity2num[entity2id[triple.second]]!! + 1
            if (!leftEntity.containsKey(relation2id[triple.third])) {
                leftEntity[relation2id[triple.third]!!] = mutableMapOf()
            }
            if (!leftEntity[relation2id[triple.third]]!!.containsKey(entity2id[triple.first])) {
                leftEntity[relation2id[triple.third]]!![entity2id[triple.first]!!] = mutableListOf()
            }
            leftEntity[relation2id[triple.third]!!]!![entity2id[triple.first]!!]!!.add(entity2id[triple.second]!!)
            if (!rightEntity.containsKey(relation2id[triple.third])) {
                rightEntity.put(relation2id[triple.third]!!, mutableMapOf())
            }
            if (!rightEntity[relation2id[triple.third]]!!.containsKey(entity2id[triple.second])) {
                rightEntity[relation2id[triple.third]]!![entity2id[triple.second]!!] = mutableListOf()
            }
            rightEntity[relation2id[triple.third]!!]!![entity2id[triple.second]!!]!!.add(entity2id[triple.first]!!)
            add(entity2id[triple.first]!!, entity2id[triple.second]!!, relation2id[triple.third]!!)
        }
        runBlocking {
            launch(Dispatchers.Default) {
                for (i in 0 until relationNum) {
                    var sum1 = 0.0
                    var sum2 = 0.0
                    var sum3 = 0.0
                    leftEntity[i].orEmpty().forEach {
                        sum1 += 1.0
                        sum2 += it.value.size.toDouble()
                        sum3 += sqr(it.value.size.toDouble())
                    }
                    leftMean[i] = if (sum1 == 0.0) 0.0 else sum2 / sum1
                    leftVar[i] = if (sum1 == 0.0) 0.0 else sum3 / sum1 - sqr(leftMean[i]!!)
                }
            }
            launch(Dispatchers.Default) {
                for (i in 0 until relationNum) {
                    var sum1 = 0.0
                    var sum2 = 0.0
                    var sum3 = 0.0
                    rightEntity[i].orEmpty().forEach {
                        sum1 += 1.0
                        sum2 += it.value.size.toDouble()
                        sum3 += sqr(it.value.size.toDouble())
                    }
                    rightMean[i] = if (sum1 == 0.0) 0.0 else sum2 / sum1
                    rightVar[i] = if (sum1 == 0.0) 0.0 else sum3 / sum1 - sqr(rightMean[i]!!)
                }
            }
        }
        logger.info("relationNum=$relationNum")
        logger.info("entityNum=$entityNum")
        return this
    }

    private fun distance(
        first: INDArray,
        second: INDArray,
    ): Double {
        if (l1Flag) return Transforms.manhattanDistance(first, second)
        val euclidean = Transforms.euclideanDistance(first, second)
        return euclidean * euclidean
    }

    private fun residual(
        head: Int,
        tail: Int,
        relation: Int,
    ): DoubleArray {
        val values = relationVec[relation].copyOf()
        val matrix = a[relation]
        for (row in 0 until n) {
            val difference = trainingEntities[head][row] - trainingEntities[tail][row]
            for (column in 0 until m) values[column] += difference * matrix[row][column]
        }
        return values
    }

    private fun distance(residual: DoubleArray): Double = residual.sumOf { if (l1Flag) abs(it) else it * it }

    protected open fun initializeTrainingEntities(): Array<DoubleArray> = entityVec

    protected open fun samplesPerEpoch(): Int = fbH.size

    override fun run() {
        adam?.reset()
        clearPredictionCaches()
        relationMatrixMap = emptyMap()
        initializeFromTransE()
        a = Array(relationNum) { Array(n) { row -> DoubleArray(m) { column -> if (row == column) 1.0 else 0.0 } } }
        trainingEntities = initializeTrainingEntities()
        trainingEntities.forEach { norm(it) }
        relationVec.forEach { norm(it) }
        train()
        clearPredictionCaches()
        relationMatrixMap = emptyMap()
    }

    private fun initializeFromTransE() {
        val model = TransE(pretrainingProperties)
        val entities = List(entityNum) { id2entity.getValue(it) }
        val relations = List(relationNum) { id2relation.getValue(it) }
        val triples =
            fbH.indices.map { i ->
                Triple(id2entity.getValue(fbH[i]), id2entity.getValue(fbL[i]), id2relation.getValue(fbR[i]))
            }
        model.prepare(entities, relations, triples)
        model.pretrain(pretrainEpochs)
        entityVec = model.entityVec
        // The rectangular identity maps the common coordinates. Nonzero initial values let extra relation axes learn.
        val bound = 1.0 / sqrt(m.toDouble())
        relationVec =
            model.copyRelationVectors().map { pretrained ->
                DoubleArray(m) { i -> if (i < pretrained.size) pretrained[i] else rand(-bound, bound) }
            }.toTypedArray()
    }

    internal data class TrainingPair(val head: Int, val tail: Int, val relation: Int, val negativeHead: Int, val negativeTail: Int)

    private fun train() {
        val samples = samplesPerEpoch()
        val order = (0 until samples).toMutableList()
        val seenEndpoints = Array(relationNum) { BitSet(trainingEntities.size) }
        for (i in fbH.indices) {
            seenEndpoints[fbR[i]].set(fbH[i])
            seenEndpoints[fbR[i]].set(fbL[i])
        }
        logger.info("samples per epoch: $samples")
        for (epoch in 0 until nepoch) {
            res = 0.0
            for (i in order.lastIndex downTo 1) {
                val j = randMax(i + 1)
                val value = order[i]
                order[i] = order[j]
                order[j] = value
            }
            var start = 0
            var batch = 0
            while (start < samples) {
                val count = minOf(batchSize ?: samplesInBatch(batch), samples - start)
                val end = start + count
                val pairs = ArrayList<TrainingPair>(count)
                val endpoints = mutableMapOf<Int, BitSet>()
                for (position in start until end) {
                    val i = order[position]
                    val head = fbH[i]
                    val tail = fbL[i]
                    val relation = fbR[i]
                    val probability =
                        if (method == 0) {
                            0.5
                        } else {
                            rightMean.getValue(relation) /
                                (rightMean.getValue(relation) + leftMean.getValue(relation))
                        }
                    val (replacement, replaceTail) =
                        sampleNegative(head, tail, relation, rand(0.0, 1.0) < probability, trainingEntities.size)
                            ?: continue
                    pairs.add(
                        TrainingPair(head, tail, relation, if (replaceTail) head else replacement, if (replaceTail) replacement else tail),
                    )
                    val ids = endpoints.getOrPut(relation) { BitSet(trainingEntities.size) }
                    ids.set(head)
                    ids.set(tail)
                    ids.set(replacement)
                }
                updateBatch(pairs)
                for ((relation, ids) in endpoints) {
                    seenEndpoints[relation].or(ids)
                    enforceConstraints(relation, ids)
                }
                start = end
                batch++
            }
            logger.info("epoch:$epoch $res")
            epochListener?.invoke(epoch + 1, res)
        }
        // A later update can change a shared entity or its projection. Recheck every observed positive and negative endpoint.
        // Scaling an entity down cannot violate a constraint already checked with another fixed matrix.
        for (relation in seenEndpoints.indices) enforceConstraints(relation, seenEndpoints[relation])
    }

    internal fun updateBatch(pairs: List<TrainingPair>) {
        val vectorGradients = mutableMapOf<DoubleArray, DoubleArray>()
        val matrixGradients = mutableMapOf<Int, Array<DoubleArray>>()
        for ((head, tail, relation, negativeHead, negativeTail) in pairs) {
            val positive = residual(head, tail, relation)
            val negative = residual(negativeHead, negativeTail, relation)
            val loss = margin + distance(positive) - distance(negative)
            check(loss.isFinite()) { "Non-finite TransR training loss" }
            if (loss <= 0.0) continue
            res += loss
            val p = DoubleArray(m) { if (l1Flag) sign(positive[it]) else 2 * positive[it] }
            val q = DoubleArray(m) { if (l1Flag) sign(negative[it]) else 2 * negative[it] }
            val matrix = a[relation]
            val matrixGradient = matrixGradients.getOrPut(relation) { Array(n) { DoubleArray(m) } }
            val headVector = trainingEntities[head]
            val tailVector = trainingEntities[tail]
            val negativeHeadVector = trainingEntities[negativeHead]
            val negativeTailVector = trainingEntities[negativeTail]
            val headGradient = vectorGradients.getOrPut(headVector) { DoubleArray(n) }
            val tailGradient = vectorGradients.getOrPut(tailVector) { DoubleArray(n) }
            val negativeHeadGradient = vectorGradients.getOrPut(negativeHeadVector) { DoubleArray(n) }
            val negativeTailGradient = vectorGradients.getOrPut(negativeTailVector) { DoubleArray(n) }
            val relationGradient = vectorGradients.getOrPut(relationVec[relation]) { DoubleArray(m) }
            for (row in 0 until n) {
                val difference = headVector[row] - tailVector[row]
                val negativeDifference = negativeHeadVector[row] - negativeTailVector[row]
                var entityGradient = 0.0
                var negativeEntityGradient = 0.0
                for (column in 0 until m) {
                    entityGradient += matrix[row][column] * p[column]
                    negativeEntityGradient += matrix[row][column] * q[column]
                    matrixGradient[row][column] += difference * p[column] - negativeDifference * q[column]
                }
                headGradient[row] += entityGradient
                tailGradient[row] -= entityGradient
                negativeHeadGradient[row] -= negativeEntityGradient
                negativeTailGradient[row] += negativeEntityGradient
            }
            for (column in 0 until m) relationGradient[column] += p[column] - q[column]
        }
        // All gradients use the same pre-update parameters, including shared TransU rows.
        for ((vector, gradient) in vectorGradients) {
            if (adam != null) {
                adam.update(vector, gradient)
            } else {
                for (i in vector.indices) vector[i] -= rate * gradient[i]
            }
        }
        for ((relation, gradient) in matrixGradients) {
            for (row in 0 until n) {
                if (adam != null) {
                    adam.update(a[relation][row], gradient[row])
                } else {
                    for (column in 0 until m) a[relation][row][column] -= rate * gradient[row][column]
                }
            }
        }
    }

    private fun enforceConstraints(
        relation: Int,
        endpoints: BitSet,
    ) {
        norm(relationVec[relation])
        var entity = endpoints.nextSetBit(0)
        while (entity >= 0) {
            val vector = trainingEntities[entity]
            norm(vector)
            constrainProjection(vector, a[relation])
            entity = endpoints.nextSetBit(entity + 1)
        }
    }

    // A finite projection onto the radial bound ||e M_r||_2 <= 1, leaving the learned matrix unchanged.
    private fun constrainProjection(
        vector: DoubleArray,
        matrix: Array<DoubleArray>,
    ) {
        var squaredLength = 0.0
        for (column in 0 until m) {
            var projected = 0.0
            for (row in 0 until n) projected += vector[row] * matrix[row][column]
            squaredLength += projected * projected
        }
        check(squaredLength.isFinite()) { "Non-finite TransR projection" }
        if (squaredLength > 1.0) {
            val length = sqrt(squaredLength)
            for (i in vector.indices) vector[i] /= length
        }
    }

    private fun sqr(x: Double): Double = x * x
}
