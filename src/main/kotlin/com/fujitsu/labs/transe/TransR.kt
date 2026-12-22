package com.fujitsu.labs.transe

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import mu.KotlinLogging
import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.linalg.indexing.NDArrayIndex
import org.nd4j.linalg.ops.transforms.Transforms
import java.io.EOFException
import java.io.IOException
import java.io.ObjectInputStream
import java.io.ObjectOutputStream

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

    constructor(fileName: String) : super(fileName) {
        m = n
    }

    constructor() : super() {
        m = n
    }

    private var relationMatrixMap: Map<String, INDArray> = mapOf()
    private var entityTable: PredictionTable? = null
    private var relationTable: PredictionTable? = null
    private var projectionBlocks: List<ProjectionBlock> = emptyList()

    private class PredictionTable(vectors: Array<DoubleArray>, ids: Map<Int, String>) {
        val values: INDArray = Nd4j.create(vectors)
        val names = vectors.indices.map { ids.getValue(it) }
        val rows = names.withIndex().associate { (index, name) -> name to values.getRow(index.toLong(), true) }
    }

    private class ProjectionBlock(val names: List<String>, val values: INDArray, val dimension: Int)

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
        clearPredictionTables()
    }

    private fun clearPredictionTables() {
        entityTable = null
        relationTable = null
        projectionBlocks = emptyList()
        entityNdMap0 = emptyMap()
        relationNdMap0 = emptyMap()
        relationMatrixMap = emptyMap()
    }

    @Synchronized
    override fun getEntityNdMap(): Map<String, INDArray> {
        if (entityNdMap0.isEmpty() && entityVec.isNotEmpty()) {
            val table = PredictionTable(entityVec, id2entity)
            entityTable = table
            entityNdMap0 = table.rows
        }
        return entityNdMap0
    }

    @Synchronized
    override fun getRelationNdMap(): Map<String, INDArray> {
        if (relationNdMap0.isEmpty() && relationVec.isNotEmpty()) {
            val table = PredictionTable(relationVec, id2relation)
            relationTable = table
            relationNdMap0 = table.rows
        }
        return relationNdMap0
    }

    @Synchronized
    fun getRelationMatrixMap(): Map<String, INDArray> {
        if (relationMatrixMap.isEmpty()) {
            // Pack consecutive relation matrices horizontally so a query can
            // project over all of them with a single GEMM per block.
            projectionBlocks = a.indices.chunked(128).map { ids ->
                val dimension = a[ids.first()][0].size
                val packed = Array(a[ids.first()].size) { row ->
                    DoubleArray(ids.size * dimension).also { values ->
                        for ((index, id) in ids.withIndex()) {
                            a[id][row].copyInto(values, index * dimension)
                        }
                    }
                }
                ProjectionBlock(ids.map { id2relation.getValue(it) }, Nd4j.create(packed), dimension)
            }
            relationMatrixMap = projectionBlocks.flatMap { block ->
                block.names.mapIndexed { index, name ->
                    name to block.values.get(
                        NDArrayIndex.all(),
                        NDArrayIndex.interval(index.toLong() * block.dimension, (index + 1L) * block.dimension),
                    )
                }
            }.toMap()
        }
        return relationMatrixMap
    }

    private fun scoreEntities(
        candidates: Map<String, INDArray>,
        target: INDArray,
        projection: INDArray? = null,
    ): Map<String, Double> {
        val table = entityTable?.takeIf { it.rows === candidates }
        val names = table?.names ?: candidates.keys.toList()
        val scores = mutableListOf<Pair<String, Double>>()
        for (start in names.indices step 8192) {
            val end = minOf(start + 8192, names.size)
            val block = table?.values?.get(NDArrayIndex.interval(start.toLong(), end.toLong()), NDArrayIndex.all())
                ?: Nd4j.vstack(names.subList(start, end).map { candidates.getValue(it) })
            val residual = if (projection == null) block.subRowVector(target) else block.mmul(projection).subiRowVector(target)
            val distances = residual.norm2(1).toDoubleVector()
            for (index in start until end) scores.add(names[index] to distances[index - start])
        }
        return scores.sortedBy { it.second }.toMap()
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
        return scoreEntities(entityMap, vecA.mmul(rMatrix).add(vecR1), rMatrix)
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
        val difference = vecR1.sub(vecA)
        val table = relationTable?.takeIf { it.rows === relationMap }
        val scores = mutableListOf<Pair<String, Double>>()
        if (table != null) {
            var start = 0
            for (block in projectionBlocks) {
                val end = start + block.names.size
                val translations = table.values.get(NDArrayIndex.interval(start.toLong(), end.toLong()), NDArrayIndex.all())
                val residual = difference.mmul(block.values).reshape('c', block.names.size.toLong(), block.dimension.toLong())
                    .subi(translations)
                val distances = residual.norm2(1).toDoubleVector()
                for ((index, name) in block.names.withIndex()) scores.add(name to distances[index])
                start = end
            }
        } else {
            // Preserve candidate maps supplied by callers through relationNdMap0.
            for ((name, translation) in relationMap) {
                scores.add(name to Transforms.euclideanDistance(difference.mmul(erMatrix.getValue(name)), translation))
            }
        }
        return scores.sortedBy { it.second }.toMap()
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
        return scoreEntities(entityMap, vecR1.mmul(rMatrix).sub(vecA), rMatrix)
    }

    override fun getNeighbours(node: String, score: Double): Map<String, Double> {
        val candidates = getEntityNdMap()
        return scoreEntities(candidates, candidates.getValue(node)).filterValues { it > score }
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
        return Transforms.euclideanDistance(vecH!!.mmul(relationMatrix).add(vecR), vecT!!.mmul(relationMatrix)) < score
    }

    override fun prepare(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): TransR {
        resetTrainingData()
        clearPredictionTables()
        leftEntity.clear()
        rightEntity.clear()
        leftMean.clear()
        rightMean.clear()
        leftVar.clear()
        rightVar.clear()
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

    private fun residual(
        head: Int,
        tail: Int,
        relation: Int,
    ): DoubleArray =
        DoubleArray(m) { column ->
            var value = relationVec[relation][column]
            for (row in 0 until n) {
                value += (trainingEntities[head][row] - trainingEntities[tail][row]) * a[relation][row][column]
            }
            value
        }

    private fun distance(residual: DoubleArray): Double = residual.sumOf { if (l1Flag) kotlin.math.abs(it) else it * it }

    protected open fun initializeTrainingEntities(): Array<DoubleArray> = entityVec

    protected open fun samplesPerEpoch(): Int = fbH.size

    override fun run() {
        clearPredictionTables()
        relationVec = Array(relationNum) { DoubleArray(m) }
        entityVec = Array(entityNum) { DoubleArray(n) }
        a = Array(relationNum) { Array(n) { DoubleArray(m) } }
        runBlocking {
            launch(Dispatchers.Default) {
                for (i in 0 until relationNum) {
                    for (jj in 0 until n) {
                        for (ii in 0 until m) {
                            if (ii == jj) {
                                a[i][jj][ii] = 1.0
                            } else {
                                a[i][jj][ii] = 0.0
                            }
                        }
                    }
                }
            }
            launch(Dispatchers.Default) {
                for (i in 0 until relationNum) {
                    for (ii in 0 until m)
                        relationVec[i][ii] = randn(0.0, 1.0 / m.toDouble(), -1.0, 1.0)
                }
            }
            launch(Dispatchers.Default) {
                for (i in 0 until entityNum) {
                    for (ii in 0 until n)
                        entityVec[i][ii] = randn(0.0, 1.0 / n, -6.0 / Math.sqrt(n.toDouble()), 6.0 / Math.sqrt(n.toDouble()))
                    norm(entityVec[i])
                }
            }
        }
        trainingEntities = initializeTrainingEntities()
        if (transRBatchSize == 0) {
            bfgs()
        } else {
            trainBatches()
        }
    }

    private fun sample(): TransRTrainingSample? {
        val i = randMax(fbH.size)
        val head = fbH[i]
        val tail = fbL[i]
        val relation = fbR[i]
        val corruptTail = rand(0.0, 1.0) < tailProbability(relation)
        val (j, replaceTail) = sampleNegative(head, tail, relation, corruptTail, trainingEntities.size) ?: return null
        return TransRTrainingSample(head, tail, relation, if (replaceTail) head else j, if (replaceTail) j else tail)
    }

    private fun tailProbability(relation: Int): Double {
        val right = rightMean.getValue(relation)
        val total = right + leftMean.getValue(relation)
        return if (method == 0 || total == 0.0) 0.5 else right / total
    }

    private fun trainBatches() {
        val samples = samplesPerEpoch()
        if (samples == 0 || nepoch == 0) return
        logger.info("samples per epoch: $samples, ND4J batch size: $transRBatchSize, precision: $transRPrecision")
        val tailProbabilities = DoubleArray(relationNum, ::tailProbability)
        TransRNegativeSampler(trainingEntities.size, fbH, fbL, fbR, leftEntity, rightEntity, tailProbabilities).use { sampler ->
            TransRBatchTrainer(trainingEntities, relationVec, a, l1Flag, margin, rate, transRPrecision).use { trainer ->
                repeat(nepoch) { epoch ->
                    val groups = List(samples) { randMax(fbH.size) }.filter(sampler::canSample).groupBy { fbR[it] }
                    val batches = groups.values.flatMap { it.chunked(transRBatchSize) }.shuffled()
                    trainer.resetLoss()
                    // Generate negatives for several consecutive mini-batches
                    // at once, keeping their endpoint indices on the device.
                    for (window in batches.chunked(maxOf(1, 8192 / transRBatchSize))) {
                        sampler.withSamples(window.flatten().toIntArray()) { endpoints ->
                            var start = 0
                            for (batch in window) {
                                val end = start + batch.size
                                trainer.train(fbR[batch.first()], endpoints.slice(start, end))
                                start = end
                            }
                        }
                    }
                    res = trainer.loss()
                    logger.info("epoch:$epoch $res")
                }
                trainer.copyToHost()
            }
        }
    }

    private fun bfgs() {
        val samples = samplesPerEpoch()
        logger.info("samples per epoch: $samples")
        for (epoch in 0 until nepoch) {
            res = 0.0
            for (k in 0 until samples) {
                val (head, tail, relation, negativeHead, negativeTail) = sample() ?: continue
                trainKb(head, tail, relation, negativeHead, negativeTail)
                norm(relationVec[relation])
                for (entity in setOf(head, tail, negativeHead, negativeTail)) {
                    norm(trainingEntities[entity])
                    norm(trainingEntities[entity], a[relation])
                }
            }
            logger.info("epoch:$epoch $res")
        }
    }

    private fun trainKb(
        head: Int,
        tail: Int,
        relation: Int,
        negativeHead: Int,
        negativeTail: Int,
    ) {
        val positive = residual(head, tail, relation)
        val negative = residual(negativeHead, negativeTail, relation)
        val loss = margin + distance(positive) - distance(negative)
        if (loss <= 0.0) return
        res += loss

        // Evaluate both residuals before updating any shared vector or projection matrix.
        val positiveGradient = DoubleArray(m) { if (l1Flag) kotlin.math.sign(positive[it]) else 2 * positive[it] }
        val negativeGradient = DoubleArray(m) { if (l1Flag) kotlin.math.sign(negative[it]) else 2 * negative[it] }
        val matrix = a[relation]
        val relationVector = relationVec[relation]
        val headVector = trainingEntities[head]
        val tailVector = trainingEntities[tail]
        val negativeHeadVector = trainingEntities[negativeHead]
        val negativeTailVector = trainingEntities[negativeTail]
        for (row in 0 until n) {
            val difference = headVector[row] - tailVector[row]
            val negativeDifference = negativeHeadVector[row] - negativeTailVector[row]
            var entityGradient = 0.0
            var negativeEntityGradient = 0.0
            for (column in 0 until m) {
                val p = positiveGradient[column]
                val q = negativeGradient[column]
                entityGradient += matrix[row][column] * p
                negativeEntityGradient += matrix[row][column] * q
                matrix[row][column] -= rate * (difference * p - negativeDifference * q)
            }
            headVector[row] -= rate * entityGradient
            tailVector[row] += rate * entityGradient
            negativeHeadVector[row] += rate * negativeEntityGradient
            negativeTailVector[row] -= rate * negativeEntityGradient
        }
        for (column in 0 until m) {
            relationVector[column] -= rate * (positiveGradient[column] - negativeGradient[column])
        }
    }

    private fun norm(
        a: DoubleArray,
        aa: Array<DoubleArray>,
    ) {
        while (true) {
            var x = 0.0
            for (ii in 0 until m) {
                var tmp = 0.0
                for (jj in 0 until n)
                    tmp += aa[jj][ii] * a[jj]
                x += sqr(tmp)
            }
            if (x > 1) {
                val lambda = 1.0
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
            } else {
                break
            }
        }
    }

    private fun sqr(x: Double): Double {
        return x * x
    }
}
