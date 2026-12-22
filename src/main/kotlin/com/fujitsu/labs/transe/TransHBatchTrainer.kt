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
    private val l1: Boolean,
    private val margin: Double,
    private val rate: Double,
    private val precision: DataType,
    private val weight: Double = 0.0,
    private val epsilon: Double = 0.0,
    initialize: Boolean = false,
    initialEntityCount: Int = entities.size,
) : AutoCloseable {
    private val embeddings = GpuEmbeddingParameters(
        entities, relations, precision, if (initialize) initialEntityCount else null,
        normalizeAllOnInit = false, uniformInitialization = true,
    )
    private val relationRows = Nd4j.createFromArray(*embeddings.relationRows.toIntArray())
    private val normalParametersStorage = GpuEmbeddingParameters(
        hostNormals, emptyArray(), precision, if (initialize) hostNormals.size else null,
        normalizeAllOnInit = true, uniformInitialization = true,
    )
    private val normals = normalParametersStorage.values
    private val workspace = Nd4j.getWorkspaceManager().createNewWorkspace(gpuTrainingWorkspaceConfiguration())
    private val ops = NDBase()
    private val entityIds = Nd4j.createFromArray(*entities.indices.toList().toIntArray())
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
            val w = ops.gather(normals, relationIds, 0)
            val translations = ops.gather(relationRows, relationIds, 0)
            val difference = ops.gather(embeddings.values, heads, 0).subi(ops.gather(embeddings.values, tails, 0))
            val wd = rowDot(difference, w)
            val residual = difference.sub(w.mulColumnVector(wd)).addi(ops.gather(embeddings.values, translations, 0))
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
            val normalGradients = ops.unsortedSegmentSum(normalContributions, relationIds.castTo(DataType.INT), hostNormals.size)
            val contributions = Nd4j.concat(0, entityGradients, gradients, entityGradients.neg())
            val ids = Nd4j.concat(0, heads, translations, tails)
            val rowGradients = ops.unsortedSegmentSum(contributions, ids.castTo(DataType.INT), embeddings.rowCount)
            applyGradients(rowGradients, normalGradients)
        }
    }

    fun trainConstraints() {
        workspace.notifyScopeEntered().use {
            applyGradients(Nd4j.zerosLike(embeddings.values), Nd4j.zerosLike(normals))
        }
    }

    private fun applyGradients(rowGradients: INDArray, normalGradients: INDArray) {
        if (weight > 0.0) {
            val ids = embeddings.entityRows(entityIds)
            val entities = ops.gather(embeddings.values, ids, 0)
            val violation = rowDot(entities, entities).subi(1.0)
            totalLoss.addi(Transforms.relu(violation).sum(0).muli(weight))
            val penalty = entities.mulColumnVector(violation.gt(0.0).castTo(precision).muli(2 * weight))
            rowGradients.addi(ops.unsortedSegmentSum(penalty, ids.castTo(DataType.INT), embeddings.rowCount))

            val translations = ops.gather(embeddings.values, relationRows, 0)
            val length = rowDot(translations, translations)
            val safeLength = length.add(length.eq(0.0).castTo(precision))
            val projection = rowDot(translations, normals)
            val cosine = projection.mul(projection).divi(safeLength)
            val violationRelation = cosine.sub(epsilon * epsilon)
            totalLoss.addi(Transforms.relu(violationRelation).sum(0).muli(weight))
            val mask = violationRelation.gt(0.0).castTo(precision)
            val factor = projection.mul(2 * weight).divi(safeLength).muli(mask)
            val relationPenalty = normals.mulColumnVector(factor)
                .subi(translations.mulColumnVector(cosine.mul(2 * weight).divi(safeLength).muli(mask)))
            normalGradients.addi(translations.mulColumnVector(factor))
            rowGradients.addi(ops.unsortedSegmentSum(relationPenalty, relationRows.castTo(DataType.INT), embeddings.rowCount))
        }
        Nd4j.getExecutioner().exec(Axpy(rowGradients, embeddings.values, embeddings.values, -rate))
        Nd4j.getExecutioner().exec(Axpy(normalGradients, normals, normals, -rate))
        normalizeNormals(normals)
    }

    private fun normalizeNormals(values: INDArray) = normalizeGpuUnitRows(values, precision)

    private fun constrainTranslations() {
        val translations = ops.gather(embeddings.values, relationRows, 0)
        val projected = hyperplaneProjection(translations, normals)
        projected.diviColumnVector(Transforms.max(projected.norm2(1), 1.0))
        Nd4j.scatterUpdate(UpdateOp.ASSIGN, embeddings.values, relationRows, projected, 1)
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
        entityIds.close()
        embeddings.close()
    }
}
