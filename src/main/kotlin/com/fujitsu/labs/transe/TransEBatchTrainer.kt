package com.fujitsu.labs.transe

import org.nd4j.linalg.api.buffer.DataType
import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.api.ops.impl.scatter.ScatterUpdate.UpdateOp
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.Axpy
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.linalg.factory.ops.NDBase
import org.nd4j.linalg.indexing.NDArrayIndex
import org.nd4j.linalg.ops.transforms.Transforms

/** Mini-batch SGD for TransE, including TransU's shared entity/predicate rows. */
internal class TransEBatchTrainer(
    entities: Array<DoubleArray>,
    relations: Array<DoubleArray>,
    private val l1: Boolean,
    private val margin: Double,
    private val rate: Double,
    private val precision: DataType,
    initialEntityCount: Int? = null,
) : AutoCloseable {
    private val embeddings = GpuEmbeddingParameters(entities, relations, precision, initialEntityCount, normalizeAllOnInit = true)
    private val relationRows = Nd4j.createFromArray(*embeddings.relationRows.toIntArray())
    private val totalLoss = Nd4j.zeros(precision, 1L)
    private val workspace = Nd4j.getWorkspaceManager().createNewWorkspace(gpuTrainingWorkspaceConfiguration())
    private val ops = NDBase()

    fun resetLoss() {
        totalLoss.assign(0.0)
    }

    fun loss(): Double = totalLoss.getDouble(0L)

    fun train(batch: TransEDeviceBatch) {
        workspace.notifyScopeEntered().use {
            val size = batch.relations.length()
            val samples = batch.samples
            val heads = embeddings.entityRows(Nd4j.concat(0, samples.heads, samples.negativeHeads))
            val tails = embeddings.entityRows(Nd4j.concat(0, samples.tails, samples.negativeTails))
            val relations = ops.gather(relationRows, Nd4j.concat(0, batch.relations, batch.relations), 0)
            val (rows, inverse) = compactGpuRows(Nd4j.concat(0, heads, relations, tails))
            val headIndices = inverse.get(NDArrayIndex.interval(0, 2 * size))
            val relationIndices = inverse.get(NDArrayIndex.interval(2 * size, 4 * size))
            val tailIndices = inverse.get(NDArrayIndex.interval(4 * size, 6 * size))
            val parameters = ops.gather(embeddings.values, rows, 0)
            val residuals = ops.gather(parameters, headIndices, 0)
                .addi(ops.gather(parameters, relationIndices, 0))
                .subi(ops.gather(parameters, tailIndices, 0))
            val distances = if (l1) residuals.norm1(1) else residuals.norm2(1)
            val losses = distances.get(NDArrayIndex.interval(0, size)).dup()
                .subi(distances.get(NDArrayIndex.interval(size, 2 * size))).addi(margin)
            totalLoss.addi(Transforms.relu(losses).sum(0))
            val active = losses.gt(0.0).castTo(precision).reshape(size, 1L)
            val gradients = (if (l1) Transforms.sign(residuals) else residuals.diviColumnVector(distances.reshape(2 * size, 1L).let { it.add(it.eq(0.0).castTo(precision)) }))
                .muliColumnVector(Nd4j.concat(0, active, active.neg()))

            // Accumulate every head, relation and tail contribution into its
            // shared row before updating. Repeated indices must be summed.
            val contributions = Nd4j.concat(0, gradients, gradients, gradients.neg())
            val rowGradients = ops.unsortedSegmentSum(contributions, inverse.castTo(DataType.INT), rows.length().toInt())
            // Retain the original per-example learning-rate scale by summing
            // gradients across the batch instead of averaging them.
            Nd4j.getExecutioner().exec(Axpy(rowGradients, parameters, parameters, -rate))
            Nd4j.scatterUpdate(UpdateOp.ASSIGN, embeddings.values, rows, parameters, 1)
            normalizeEntityRows()
        }
    }

    private val entityIds = Nd4j.createFromArray(*entities.indices.toList().toIntArray())

    private fun normalizeEntityRows() {
        if (entityIds.isEmpty) return
        val ids = embeddings.entityRows(entityIds)
        val values = ops.gather(embeddings.values, ids, 0)
        normalizeGpuUnitRows(values, precision)
        Nd4j.scatterUpdate(UpdateOp.ASSIGN, embeddings.values, ids, values, 1)
    }

    fun normalizeEntities() {
        workspace.notifyScopeEntered().use { normalizeEntityRows() }
    }

    fun copyToHost() = embeddings.copyToHost()

    override fun close() {
        workspace.destroyWorkspace()
        totalLoss.close()
        relationRows.close()
        entityIds.close()
        embeddings.close()
    }
}
