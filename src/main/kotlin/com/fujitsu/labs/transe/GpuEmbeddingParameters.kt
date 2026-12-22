package com.fujitsu.labs.transe

import org.nd4j.linalg.api.buffer.DataType
import org.nd4j.linalg.api.memory.conf.WorkspaceConfiguration
import org.nd4j.linalg.api.memory.enums.LearningPolicy
import org.nd4j.linalg.api.memory.enums.SpillPolicy
import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.api.ops.impl.transforms.custom.Unique
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.linalg.factory.ops.NDBase
import org.nd4j.linalg.indexing.NDArrayIndex
import org.nd4j.linalg.ops.transforms.Transforms
import kotlin.math.sqrt

internal fun gpuTrainingWorkspaceConfiguration(): WorkspaceConfiguration =
    WorkspaceConfiguration.builder()
        .policyLearning(LearningPolicy.OVER_TIME)
        .cyclesBeforeInitialization(3)
        .policySpill(SpillPolicy.REALLOCATE)
        .build()

internal fun uploadGpuMatrix(values: Array<DoubleArray>, precision: DataType): INDArray =
    if (precision == DataType.FLOAT) {
        Nd4j.createFromArray(Array(values.size) { row -> FloatArray(values[row].size) { values[row][it].toFloat() } })
    } else {
        Nd4j.createFromArray(values)
    }

internal fun rowDot(a: INDArray, b: INDArray): INDArray = a.mul(b).sum(1).reshape(a.size(0), 1L)

internal fun normalizeGpuUnitRows(values: INDArray, precision: DataType) {
    val lengths = values.norm2(1).reshape(values.size(0), 1L)
    val zero = lengths.eq(0.0).castTo(precision)
    values.diviColumnVector(lengths.add(zero))
    values.get(NDArrayIndex.all(), NDArrayIndex.interval(0, 1)).addi(zero)
}

internal fun compactGpuRows(ids: INDArray): Pair<INDArray, INDArray> {
    // ND4J 1.0.0-M2.1 requires explicit allocation for Unique's dynamic outputs.
    val unique = Unique()
    unique.addInputArgument(ids)
    val shapes = unique.calculateOutputShape()
    val rowIndices = Nd4j.create(shapes[0])
    val inverse = Nd4j.create(shapes[1])
    unique.addOutputArgument(rowIndices, inverse)
    Nd4j.exec(unique)
    return rowIndices to inverse
}

/** Device-resident embedding rows, retaining the host aliases used by TransU. */
internal class GpuEmbeddingParameters(
    entities: Array<DoubleArray>,
    relations: Array<DoubleArray>,
    private val precision: DataType,
    initialEntityCount: Int?,
    normalizeAllOnInit: Boolean = false,
    private val uniformInitialization: Boolean = false,
    private val initializationBound: Double? = null,
) : AutoCloseable {
    private val hostVectors = (entities.asList() + relations.asList()).distinct()
    private val vectorIds = hostVectors.withIndex().associate { (id, vector) -> vector to id }
    private val entityRows = entities.map { vectorIds.getValue(it) }.let { rows ->
        if (rows.withIndex().all { (index, row) -> index == row }) null else Nd4j.createFromArray(*rows.toIntArray())
    }
    val relationRows = relations.map { vectorIds.getValue(it) }
    val rowCount = hostVectors.size
    val dimension = hostVectors.first().size
    private val ops = NDBase()
    val values = if (initialEntityCount == null) uploadGpuMatrix(hostVectors.toTypedArray(), precision)
        else initializeVectors(initialEntityCount, normalizeAllOnInit)

    fun entityRows(ids: INDArray): INDArray = entityRows?.let { ops.gather(it, ids, 0) } ?: ids

    private fun initializeVectors(entityCount: Int, normalizeAll: Boolean): INDArray {
        val values = Nd4j.createUninitialized(precision, longArrayOf(rowCount.toLong(), dimension.toLong()), 'c')
        val workspace = Nd4j.getWorkspaceManager().createNewWorkspace(gpuTrainingWorkspaceConfiguration())
        try {
            fun initializeBlock(start: Int, end: Int, bound: Double, normalize: Boolean) {
                val rows = values.get(NDArrayIndex.interval(start.toLong(), end.toLong()), NDArrayIndex.all())
                val deviation = 1.0 / dimension
                if (uniformInitialization) {
                    Nd4j.rand(rows).muli(2 * bound).subi(bound)
                } else {
                    Nd4j.randn(rows).muli(deviation)
                    // Rejection sampling retains the original truncated Gaussian.
                    do {
                        val retry = workspace.notifyScopeEntered().use {
                            val invalid = Transforms.abs(rows, true).gt(bound)
                            if (!invalid.any()) {
                                false
                            } else {
                                val replacements = Nd4j.randn(precision, *rows.shape()).muli(deviation)
                                rows.assign(ops.where(replacements, rows, invalid))
                                true
                            }
                        }
                    } while (retry)
                }
                if (normalize) {
                    workspace.notifyScopeEntered().use {
                        rows.diviColumnVector(Transforms.max(rows.norm2(1), 1.0))
                    }
                }
            }
            fun initialize(start: Int, end: Int, bound: Double, normalize: Boolean) {
                for (offset in start until end step 8192) {
                    initializeBlock(offset, offset + minOf(8192, end - offset), bound, normalize)
                }
            }
            val bound = initializationBound ?: (6.0 / sqrt(dimension.toDouble()))
            if (normalizeAll) {
                // TransE initializes translations and entities identically.
                initialize(0, rowCount, bound, true)
            } else if (uniformInitialization) {
                initialize(0, entityCount, bound, true)
                initialize(entityCount, rowCount, bound, false)
            } else {
                // TransR uses a distinct initialization for predicate-only rows.
                initialize(0, entityCount, bound, true)
                initialize(entityCount, rowCount, 1.0, false)
            }
        } finally {
            workspace.destroyWorkspace()
        }
        return values
    }

    fun copyToHost() {
        Nd4j.getExecutioner().commit()
        val learned = values.toDoubleMatrix()
        for ((id, vector) in hostVectors.withIndex()) learned[id].copyInto(vector)
    }

    override fun close() {
        entityRows?.close()
        values.close()
    }
}
