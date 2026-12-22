package com.fujitsu.labs.transe

import org.nd4j.linalg.api.buffer.DataType
import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.api.ops.impl.scatter.ScatterUpdate.UpdateOp
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.Axpy
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.linalg.factory.ops.NDBase
import org.nd4j.linalg.indexing.NDArrayIndex
import org.nd4j.linalg.ops.transforms.Transforms
import java.util.BitSet

internal data class TransRTrainingSample(
    val head: Int,
    val tail: Int,
    val relation: Int,
    val negativeHead: Int,
    val negativeTail: Int,
)

/** Relation-specific GEMMs and one summed SGD update per mixed-relation minibatch. */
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
    private val entityDimension = entities.first().size
    private val relationDimension = relations.firstOrNull()?.size ?: entityDimension
    private val dimension = maxOf(entityDimension, relationDimension)
    // Padding permits rectangular projections while retaining shared row identity.
    private val hostRows = (entities.asList() + relations.asList()).distinct().associateWith { vector ->
        if (vector.size == dimension) vector else vector.copyOf(dimension)
    }
    private val embeddings = GpuEmbeddingParameters(
        entities.map { hostRows.getValue(it) }.toTypedArray(),
        relations.map { hostRows.getValue(it) }.toTypedArray(), precision, initialEntityCount,
    )
    private val vectors = embeddings.values
    private val relationRows = embeddings.relationRows
    private val ops = NDBase()
    private val matrices = if (initialEntityCount == null) projections.map { uploadGpuMatrix(it, precision) }
        else projections.map {
            uploadGpuMatrix(Array(entityDimension) { row -> DoubleArray(relationDimension) { col -> if (row == col) 1.0 else 0.0 } }, precision)
        }
    private val totalLoss = Nd4j.zeros(precision, 1L)
    private val workspace = Nd4j.getWorkspaceManager().createNewWorkspace(gpuTrainingWorkspaceConfiguration())

    fun resetLoss() { totalLoss.assign(0.0) }
    fun loss(): Double = totalLoss.getDouble(0L)

    private fun columns(values: INDArray, size: Int): INDArray =
        if (size == dimension) values else values.get(NDArrayIndex.all(), NDArrayIndex.interval(0L, size.toLong()))

    private fun pad(values: INDArray, size: Int): INDArray =
        if (size == dimension) values else Nd4j.concat(1, values, Nd4j.zeros(precision, values.size(0), (dimension - size).toLong()))

    fun train(batch: List<TransRTrainingSample>) {
        if (batch.isEmpty()) return
        workspace.notifyScopeEntered().use {
            val samples = TransRDeviceSamples(
                Nd4j.createFromArray(*batch.map { it.head }.toIntArray()),
                Nd4j.createFromArray(*batch.map { it.tail }.toIntArray()),
                Nd4j.createFromArray(*batch.map { it.negativeHead }.toIntArray()),
                Nd4j.createFromArray(*batch.map { it.negativeTail }.toIntArray()),
            )
            trainMixedDevice(TransEDeviceBatch(Nd4j.createFromArray(*batch.map { it.relation }.toIntArray()), samples), null)
        }
    }

    fun train(relation: Int, samples: TransRDeviceSamples) {
        workspace.notifyScopeEntered().use {
            trainMixedDevice(TransEDeviceBatch(Nd4j.valueArrayOf(longArrayOf(samples.heads.length()), relation.toDouble(), DataType.INT), samples), null)
        }
    }

    fun trainWindow(batches: List<TransRDeviceBatch>) {
        for (batch in batches) train(batch.relation, batch.samples)
    }

    fun trainMixed(batch: TransEDeviceBatch, seen: Array<BitSet>) {
        workspace.notifyScopeEntered().use { trainMixedDevice(batch, seen) }
    }

    private fun trainMixedDevice(batch: TransEDeviceBatch, seen: Array<BitSet>?) {
        val relationIds = batch.relations.toIntVector()
        val grouped = relationIds.indices.groupBy { relationIds[it] }
        val ids = mutableListOf<INDArray>()
        val contributions = mutableListOf<INDArray>()
        val endpointGroups = mutableMapOf<Int, INDArray>()
        for ((relation, indices) in grouped) {
            val selected = Nd4j.createFromArray(*indices.toIntArray())
            val samples = batch.samples
            val heads = Nd4j.concat(0, ops.gather(samples.heads, selected, 0), ops.gather(samples.negativeHeads, selected, 0))
            val tails = Nd4j.concat(0, ops.gather(samples.tails, selected, 0), ops.gather(samples.negativeTails, selected, 0))
            val endpoints = Nd4j.concat(0, heads, tails)
            val (uniqueEndpoints, _) = compactGpuRows(endpoints)
            endpointGroups[relation] = uniqueEndpoints
            seen?.let { observed -> uniqueEndpoints.toIntVector().forEach { observed[relation].set(it) } }
            val headRows = embeddings.entityRows(heads)
            val tailRows = embeddings.entityRows(tails)
            val translationRow = Nd4j.createFromArray(relationRows[relation])
            val matrix = matrices[relation]
            val difference = columns(ops.gather(vectors, headRows, 0), entityDimension)
                .sub(columns(ops.gather(vectors, tailRows, 0), entityDimension))
            val translation = columns(ops.gather(vectors, translationRow, 0), relationDimension)
            val residual = difference.mmul(matrix).addiRowVector(translation)
            val distances = if (l1) residual.norm1(1) else residual.mul(residual).sum(1)
            val size = indices.size.toLong()
            val losses = distances.get(NDArrayIndex.interval(0L, size))
                .subi(distances.get(NDArrayIndex.interval(size, 2 * size))).addi(margin)
            totalLoss.addi(Transforms.relu(losses).sum(0))
            val active = losses.gt(0.0).castTo(precision).reshape(size, 1L)
            val gradient = (if (l1) Transforms.sign(residual) else residual.muli(2.0))
                .muliColumnVector(Nd4j.concat(0, active, active.neg()))
            val entityGradient = pad(gradient.mmul(matrix.transpose()), entityDimension)
            val translationGradient = pad(gradient.sum(0).reshape(1L, relationDimension.toLong()), relationDimension)
            ids.add(Nd4j.concat(0, headRows, tailRows, translationRow))
            contributions.add(Nd4j.concat(0, entityGradient, entityGradient.neg(), translationGradient))
            val matrixGradient = difference.transpose().mmul(gradient)
            Nd4j.getExecutioner().exec(Axpy(matrixGradient, matrix, matrix, -rate))
        }
        if (ids.isNotEmpty()) {
            val (rows, inverse) = compactGpuRows(Nd4j.concat(0, *ids.toTypedArray()))
            val gradient = ops.unsortedSegmentSum(Nd4j.concat(0, *contributions.toTypedArray()), inverse.castTo(DataType.INT), rows.length().toInt())
            val parameters = ops.gather(vectors, rows, 0)
            Nd4j.getExecutioner().exec(Axpy(gradient, parameters, parameters, -rate))
            Nd4j.scatterUpdate(UpdateOp.ASSIGN, vectors, rows, parameters, 1)
        }
        for ((relation, endpoints) in endpointGroups) constrain(relation, endpoints)
    }

    private fun constrain(relation: Int, endpoints: INDArray?) {
        val translationRow = Nd4j.createFromArray(relationRows[relation])
        val translation = ops.gather(vectors, translationRow, 0)
        translation.diviColumnVector(Transforms.max(translation.norm2(1), 1.0))
        Nd4j.scatterUpdate(UpdateOp.ASSIGN, vectors, translationRow, translation, 1)
        if (endpoints == null) return
        val rows = embeddings.entityRows(endpoints)
        val parameters = ops.gather(vectors, rows, 0)
        val scale = Transforms.max(parameters.norm2(1), 1.0)
        val projectedScale = Transforms.max(columns(parameters, entityDimension).mmul(matrices[relation]).norm2(1), 1.0)
        parameters.diviColumnVector(Transforms.max(scale, projectedScale))
        Nd4j.scatterUpdate(UpdateOp.ASSIGN, vectors, rows, parameters, 1)
    }

    fun enforceObserved(seen: Array<BitSet>) {
        for (relation in seen.indices) workspace.notifyScopeEntered().use {
            val ids = seen[relation].stream().toArray()
            constrain(relation, if (ids.isEmpty()) null else Nd4j.createFromArray(*ids))
        }
    }

    fun copyToHost() {
        embeddings.copyToHost()
        for ((host, padded) in hostRows) if (host !== padded) padded.copyInto(host, endIndex = host.size)
        for ((id, matrix) in matrices.withIndex()) projections[id] = matrix.toDoubleMatrix()
    }

    override fun close() {
        workspace.destroyWorkspace()
        totalLoss.close()
        matrices.forEach { it.close() }
        embeddings.close()
    }
}
