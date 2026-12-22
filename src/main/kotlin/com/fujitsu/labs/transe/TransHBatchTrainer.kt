package com.fujitsu.labs.transe

import org.nd4j.linalg.api.buffer.DataType
import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.api.ops.impl.scatter.ScatterUpdate.UpdateOp
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.Axpy
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.linalg.factory.ops.NDBase
import org.nd4j.linalg.indexing.NDArrayIndex
import org.nd4j.linalg.ops.transforms.Transforms

internal fun hyperplaneProjection(rows: INDArray, normals: INDArray): INDArray =
    rows.sub(normals.mulColumnVector(rowDot(rows, normals)))

/** Matrix-free hyperplane gradients and SGD, including shared predicate rows. */
internal class TransHBatchTrainer(
    entities: Array<DoubleArray>,
    relations: Array<DoubleArray>,
    private val hostNormals: Array<DoubleArray>,
    private val shared: Boolean,
    private val l1: Boolean,
    private val margin: Double,
    private val rate: Double,
    private val precision: DataType,
    private val weight: Double = 0.0,
    private val epsilon: Double = 0.0,
    initialize: Boolean = false,
) : AutoCloseable {
    private val embeddings = GpuEmbeddingParameters(
        entities, relations, precision, if (initialize) entities.size else null,
        normalizeAllOnInit = shared, uniformInitialization = !shared, initializationBound = if (shared) 1.0 else null,
    )
    private val relationRows = Nd4j.createFromArray(*embeddings.relationRows.toIntArray())
    private val normalParametersStorage = GpuEmbeddingParameters(
        hostNormals, emptyArray(), precision, if (initialize) hostNormals.size else null,
        normalizeAllOnInit = true, uniformInitialization = !shared, initializationBound = if (shared) 1.0 else null,
    )
    private val normals = normalParametersStorage.values
    private val relationByRow = if (shared) Nd4j.createFromArray(*IntArray(embeddings.rowCount).also { ids ->
        embeddings.relationRows.forEachIndexed { relation, row -> ids[row] = relation }
    }) else null
    private val workspace = Nd4j.getWorkspaceManager().createNewWorkspace(gpuTrainingWorkspaceConfiguration())
    private val ops = NDBase()
    private val entityCount = entities.size
    private val totalLoss = Nd4j.zeros(precision, 1L)

    init {
        if (initialize) workspace.notifyScopeEntered().use {
            normalizeNormals(normals)
            constrainTranslations()
        }
    }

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
            val relationIds = Nd4j.concat(0, batch.relations, batch.relations)
            val (normalIds, normalInverse) = compactGpuRows(relationIds)
            val normalParameters = ops.gather(normals, normalIds, 0)
            val w = ops.gather(normalParameters, normalInverse, 0)
            val translations = ops.gather(relationRows, relationIds, 0)
            val (rows, inverse) = compactGpuRows(Nd4j.concat(0, heads, translations, tails))
            val parameters = ops.gather(embeddings.values, rows, 0)
            val headIndices = inverse.get(NDArrayIndex.interval(0, 2 * size))
            val translationIndices = inverse.get(NDArrayIndex.interval(2 * size, 4 * size))
            val tailIndices = inverse.get(NDArrayIndex.interval(4 * size, 6 * size))
            val difference = ops.gather(parameters, headIndices, 0).subi(ops.gather(parameters, tailIndices, 0))
            val wd = rowDot(difference, w)
            val residual = difference.sub(w.mulColumnVector(wd)).addi(ops.gather(parameters, translationIndices, 0))
            val distances = if (l1) residual.norm1(1) else rowDot(residual, residual).reshape(2 * size)
            val losses = distances.get(NDArrayIndex.interval(0, size))
                .subi(distances.get(NDArrayIndex.interval(size, 2 * size))).addi(margin)
            totalLoss.addi(Transforms.relu(losses).sum(0))
            val active = losses.gt(0.0).castTo(precision).reshape(size, 1L)
            val gradients = (if (l1) Transforms.sign(residual) else residual.muli(2.0))
                .muliColumnVector(Nd4j.concat(0, active, active.neg()))
            val wg = rowDot(w, gradients)
            val entityGradients = gradients.sub(w.mulColumnVector(wg))
            val normalContributions = gradients.mulColumnVector(wd).addi(difference.mulColumnVector(wg)).negi()
            val normalGradients = ops.unsortedSegmentSum(normalContributions, normalInverse.castTo(DataType.INT), normalIds.length().toInt())
            val contributions = Nd4j.concat(0, entityGradients, gradients, entityGradients.neg())
            val rowGradients = ops.unsortedSegmentSum(contributions, inverse.castTo(DataType.INT), rows.length().toInt())
            val step = if (shared) rate else rate / batch.sampleCount

            if (!shared) {
                val violation = rowDot(parameters, parameters).subi(1.0)
                val entityMask = rows.lt(entityCount).castTo(precision).reshape(rows.length(), 1L)
                totalLoss.addi(Transforms.relu(violation).muli(entityMask).sum(0).muli(weight))
                rowGradients.addi(parameters.mulColumnVector(violation.gt(0.0).castTo(precision).muli(entityMask).muli(2 * weight)))
            }
            val originalTranslations = if (shared) null else ops.gather(embeddings.values, ops.gather(relationRows, normalIds, 0), 0)
            Nd4j.getExecutioner().exec(Axpy(rowGradients, parameters, parameters, -step))
            if (shared) parameters.diviColumnVector(Transforms.max(parameters.norm2(1), 1.0))
            Nd4j.scatterUpdate(UpdateOp.ASSIGN, embeddings.values, rows, parameters, 1)

            if (!shared) {
                // The orthogonality penalty is evaluated on the pre-update translations.
                val relationRowsUsed = ops.gather(relationRows, normalIds, 0)
                val original = checkNotNull(originalTranslations)
                val length = rowDot(original, original)
                val safeLength = length.add(length.eq(0.0).castTo(precision))
                val projection = rowDot(original, normalParameters)
                val cosine = projection.mul(projection).divi(safeLength)
                val violation = cosine.sub(epsilon * epsilon)
                totalLoss.addi(Transforms.relu(violation).sum(0).muli(weight))
                val mask = violation.gt(0.0).castTo(precision)
                val factor = projection.mul(2 * weight).divi(safeLength).muli(mask)
                val penalty = normalParameters.mulColumnVector(factor)
                    .subi(original.mulColumnVector(cosine.mul(2 * weight).divi(safeLength).muli(mask)))
                normalGradients.addi(original.mulColumnVector(factor))
                val updated = ops.gather(embeddings.values, relationRowsUsed, 0).subi(penalty.muli(step))
                Nd4j.scatterUpdate(UpdateOp.ASSIGN, embeddings.values, relationRowsUsed, updated, 1)
            }
            Nd4j.getExecutioner().exec(Axpy(normalGradients, normalParameters, normalParameters, -step))
            normalizeNormals(normalParameters)
            Nd4j.scatterUpdate(UpdateOp.ASSIGN, normals, normalIds, normalParameters, 1)
            if (shared) {
                // Only shared translations affected by this batch need projection.
                // For small relation tables projecting the complete table is cheaper.
                if (hostNormals.size > rows.length()) {
                    val (affected, _) = compactGpuRows(ops.gather(checkNotNull(relationByRow), rows, 0))
                    constrainTranslations(affected)
                } else constrainTranslations()
            }
        }
    }

    private fun normalizeNormals(values: INDArray) {
        val lengths = values.norm2(1).reshape(values.size(0), 1L)
        val zero = lengths.eq(0.0).castTo(precision)
        values.diviColumnVector(lengths.add(zero))
        values.get(NDArrayIndex.all(), NDArrayIndex.interval(0, 1)).addi(zero)
    }

    private fun constrainTranslations(ids: INDArray? = null) {
        val selectedRows = if (ids == null) relationRows else ops.gather(relationRows, ids, 0)
        val selectedNormals = if (ids == null) normals else ops.gather(normals, ids, 0)
        val translations = ops.gather(embeddings.values, selectedRows, 0)
        val projected = hyperplaneProjection(translations, selectedNormals)
        projected.diviColumnVector(Transforms.max(projected.norm2(1), 1.0))
        Nd4j.scatterUpdate(UpdateOp.ASSIGN, embeddings.values, selectedRows, projected, 1)
    }

    fun copyToHost() {
        embeddings.copyToHost()
        normalParametersStorage.copyToHost()
    }

    override fun close() {
        workspace.destroyWorkspace()
        totalLoss.close()
        normalParametersStorage.close()
        relationRows.close()
        relationByRow?.close()
        embeddings.close()
    }
}
