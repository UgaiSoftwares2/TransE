package com.fujitsu.labs.transe

import org.nd4j.linalg.api.buffer.DataType
import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.api.ops.impl.scatter.ScatterUpdate.UpdateOp
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.Axpy
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.linalg.factory.ops.NDBase
import org.nd4j.linalg.indexing.NDArrayIndex
import org.nd4j.linalg.ops.transforms.Transforms

internal data class TransRTrainingSample(
    val head: Int,
    val tail: Int,
    val relation: Int,
    val negativeHead: Int,
    val negativeTail: Int,
)

/** Trains a batch of samples sharing a projection matrix on the ND4J backend. */
internal class TransRBatchTrainer(
    entities: Array<DoubleArray>,
    relations: Array<DoubleArray>,
    private val projections: Array<Array<DoubleArray>>,
    private val l1: Boolean,
    private val margin: Double,
    private val rate: Double,
    private val precision: DataType = DataType.DOUBLE,
    initialEntityCount: Int? = null,
) : AutoCloseable {
    private val embeddings = GpuEmbeddingParameters(entities, relations, precision, initialEntityCount)
    private val vectors = embeddings.values
    private val relationRows = embeddings.relationRows
    private val ops = NDBase()
    private val workspaceConfiguration = gpuTrainingWorkspaceConfiguration()
    private val matrices = if (initialEntityCount == null) projections.map { uploadGpuMatrix(it, precision) } else initializeMatrices()
    private val totalLoss = Nd4j.zeros(precision, 1L)
    private val workspace = Nd4j.getWorkspaceManager().createNewWorkspace(workspaceConfiguration)
    private val windowWorkspace = Nd4j.getWorkspaceManager().createNewWorkspace(workspaceConfiguration)

    fun resetLoss() {
        totalLoss.assign(0.0)
    }

    fun loss(): Double = totalLoss.getDouble(0L)

    private fun initializeMatrices(): List<INDArray> {
        if (projections.isEmpty()) return emptyList()
        val dimension = embeddings.dimension
        val indices = ops.range(0.0, dimension.toDouble(), 1.0, DataType.INT)
        val identity = ops.oneHot(indices, dimension, -1, 1.0, 0.0, precision)
        val matrices = projections.map { identity.dup() }
        Nd4j.getExecutioner().commit()
        identity.close()
        indices.close()
        return matrices
    }

    fun train(batch: List<TransRTrainingSample>) {
        workspace.notifyScopeEntered().use {
            val samples = TransRDeviceSamples(
                Nd4j.createFromArray(*batch.map { it.head }.toIntArray()),
                Nd4j.createFromArray(*batch.map { it.tail }.toIntArray()),
                Nd4j.createFromArray(*batch.map { it.negativeHead }.toIntArray()),
                Nd4j.createFromArray(*batch.map { it.negativeTail }.toIntArray()),
            )
            trainDevice(batch.first().relation, samples)
        }
    }

    fun train(relation: Int, samples: TransRDeviceSamples) {
        workspace.notifyScopeEntered().use {
            trainDevice(relation, samples)
        }
    }

    private fun endpointRows(samples: TransRDeviceSamples): INDArray {
        val endpointIds = Nd4j.concat(0, samples.heads, samples.negativeHeads, samples.tails, samples.negativeTails)
        return embeddings.entityRows(endpointIds)
    }

    fun trainWindow(batches: List<TransRDeviceBatch>) {
        if (batches.isEmpty()) return
        // Bound the cost of dynamic shape calculation and temporary storage.
        val groupSize = maxOf(1, (512L / batches.maxOf { it.samples.heads.length() }).toInt())
        for (group in batches.chunked(groupSize)) trainGroup(group)
    }

    private fun trainGroup(batches: List<TransRDeviceBatch>) {
        if (batches.size == 1) {
            val batch = batches.first()
            train(batch.relation, batch.samples)
            return
        }
        windowWorkspace.notifyScopeEntered().use {
            val parameterCount = embeddings.rowCount.toLong()
            val endpoints = batches.map { endpointRows(it.samples) }
            // Encode the batch number in a 64-bit key. Unique preserves first
            // appearance order, so each batch's compact rows are consecutive.
            // Shape inference and duplicate removal run only once per window.
            val keys = batches.mapIndexed { index, batch ->
                Nd4j.concat(0, endpoints[index], Nd4j.createFromArray(relationRows[batch.relation]))
                    .castTo(DataType.LONG).addi(index * parameterCount)
            }
            val (uniqueKeys, inverse) = compactGpuRows(Nd4j.concat(0, *keys.toTypedArray()))
            val batchIds = uniqueKeys.div(parameterCount).castTo(DataType.INT)
            val counts = deviceHistogram(batchIds, batches.size).toIntVector()
            val rowIndices = uniqueKeys.sub(batchIds.castTo(DataType.LONG).muli(parameterCount)).castTo(DataType.INT)
            var rowStart = 0L
            var inverseStart = 0L
            for ((index, batch) in batches.withIndex()) {
                val size = batch.samples.heads.length()
                val rowEnd = rowStart + counts[index]
                val inverseEnd = inverseStart + 4 * size + 1
                workspace.notifyScopeEntered().use {
                    val rows = rowIndices.get(NDArrayIndex.interval(rowStart, rowEnd))
                    val local = inverse.get(NDArrayIndex.interval(inverseStart, inverseEnd)).subi(rowStart)
                    trainCompacted(batch.relation, size, endpoints[index], rows, local)
                }
                rowStart = rowEnd
                inverseStart = inverseEnd
            }
        }
    }

    private fun trainDevice(relation: Int, samples: TransRDeviceSamples) {
        val endpoints = endpointRows(samples)
        val (rowIndices, inverse) = compactGpuRows(Nd4j.concat(0, endpoints, Nd4j.createFromArray(relationRows[relation])))
        trainCompacted(relation, samples.heads.length(), endpoints, rowIndices, inverse)
    }

    private fun trainCompacted(relation: Int, size: Long, endpoints: INDArray, rowIndices: INDArray, inverse: INDArray) {
        val relationRow = relationRows[relation]
        val rows = rowIndices.length().toInt()
        val headIndices = inverse.get(NDArrayIndex.interval(0, 2 * size))
        val tailIndices = inverse.get(NDArrayIndex.interval(2 * size, 4 * size))
        val relationLocal = inverse.get(NDArrayIndex.interval(4 * size, 4 * size + 1))
        val parameters = ops.gather(vectors, rowIndices, 0)
        val translation = ops.gather(parameters, relationLocal, 0)
        val matrix = matrices[relation]
        val relationMask = ops.oneHot(relationLocal, rows, -1, 1.0, 0.0, precision).reshape(rows.toLong(), 1L)
        val relationParticipates = endpoints.eq(relationRow).castTo(precision).sum(0).gt(0.0).castTo(precision)
        val participants = relationMask.mul(relationParticipates.rsub(1.0)).rsubi(1.0)
        val headIncidence = ops.oneHot(headIndices, rows, -1, 1.0, 0.0, precision)
        val tailIncidence = ops.oneHot(tailIndices, rows, -1, 1.0, 0.0, precision)
        val sampleIncidence = headIncidence.subi(tailIncidence)
        val differences = ops.gather(parameters, headIndices, 0).subi(ops.gather(parameters, tailIndices, 0))
        val residuals = differences.mmul(matrix).addiRowVector(translation)
        val distances = distance(residuals)
        val losses = distances.get(NDArrayIndex.interval(0, size))
            .subi(distances.get(NDArrayIndex.interval(size, 2 * size))).addi(margin)
        totalLoss.addi(Transforms.relu(losses).sum(0))
        val active = losses.gt(0.0).castTo(precision).reshape(size, 1L)

        // Positives and negatives share a GEMM; multiplication by the
        // transposed incidence matrix accumulates repeated parameter rows.
        val signedGradients = gradient(residuals).muliColumnVector(Nd4j.concat(0, active, active.neg()))
        val vectorGradient = sampleIncidence.transpose().mmul(signedGradients).mmul(matrix.transpose())
        val translationGradient = signedGradients.sum(0).reshape(1L, matrix.columns().toLong())
        vectorGradient.addi(relationMask.mmul(translationGradient))
        val matrixGradient = differences.transpose().mmul(signedGradients)
        val step = rate / size
        Nd4j.getExecutioner().exec(Axpy(vectorGradient, parameters, parameters, -step))
        Nd4j.getExecutioner().exec(Axpy(matrixGradient, matrix, matrix, -step))

        // Project the updated parameters onto the unit ball, including
        // the projected entity norm constraint ||e M_r|| <= 1.
        val scale = Transforms.max(parameters.norm2(1), 1.0).reshape(rows.toLong(), 1L)
        val projectedScale = Transforms.max(parameters.mmul(matrix).norm2(1), 1.0)
            .reshape(rows.toLong(), 1L).subi(1.0).muli(participants).addi(1.0)
        parameters.diviColumnVector(Transforms.max(scale, projectedScale))
        Nd4j.scatterUpdate(UpdateOp.ASSIGN, vectors, rowIndices, parameters, 1)
    }

    private fun distance(residual: INDArray): INDArray =
        if (l1) residual.norm1(1) else residual.mul(residual).sum(1)

    private fun gradient(residual: INDArray): INDArray =
        if (l1) Transforms.sign(residual) else residual.mul(2.0)

    fun copyToHost() {
        embeddings.copyToHost()
        for ((id, matrix) in matrices.withIndex()) projections[id] = matrix.toDoubleMatrix()
    }

    override fun close() {
        workspace.destroyWorkspace()
        windowWorkspace.destroyWorkspace()
        totalLoss.close()
        matrices.forEach { it.close() }
        embeddings.close()
    }
}
