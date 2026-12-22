package com.fujitsu.labs.transe

import org.nd4j.linalg.api.buffer.DataType
import org.nd4j.linalg.api.memory.conf.WorkspaceConfiguration
import org.nd4j.linalg.api.memory.enums.LearningPolicy
import org.nd4j.linalg.api.memory.enums.SpillPolicy
import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.api.ops.impl.scatter.ScatterUpdate.UpdateOp
import org.nd4j.linalg.api.ops.impl.transforms.custom.Unique
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.Axpy
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.linalg.factory.ops.NDBase
import org.nd4j.linalg.indexing.NDArrayIndex
import org.nd4j.linalg.ops.transforms.Transforms
import kotlin.math.sqrt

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
    // DoubleArray equality is reference equality. A shared TransU parameter
    // occupies exactly one row, including predicate-only training entities.
    private val hostVectors = (entities.asList() + relations.asList()).distinct()
    private val vectorIds = hostVectors.withIndex().associate { (id, vector) -> vector to id }
    private val entityRows = entities.map { vectorIds.getValue(it) }.let { rows ->
        // The ordinary TransR and TransU training universes already use the
        // same row order as the parameter table. Gather only if rows alias.
        if (rows.withIndex().all { (index, row) -> index == row }) null else Nd4j.createFromArray(*rows.toIntArray())
    }
    private val relationRows = relations.map { vectorIds.getValue(it) }
    private val ops = NDBase()
    private val workspaceConfiguration = WorkspaceConfiguration.builder()
        .policyLearning(LearningPolicy.OVER_TIME)
        .cyclesBeforeInitialization(3)
        .policySpill(SpillPolicy.REALLOCATE)
        .build()
    private val vectors = if (initialEntityCount == null) upload(hostVectors.toTypedArray()) else initializeVectors(initialEntityCount)
    private val matrices = if (initialEntityCount == null) projections.map { upload(it) } else initializeMatrices()
    private val totalLoss = Nd4j.zeros(precision, 1L)
    private val workspace = Nd4j.getWorkspaceManager().createNewWorkspace(workspaceConfiguration)
    private val windowWorkspace = Nd4j.getWorkspaceManager().createNewWorkspace(workspaceConfiguration)

    fun resetLoss() {
        totalLoss.assign(0.0)
    }

    fun loss(): Double = totalLoss.getDouble(0L)

    private fun upload(values: Array<DoubleArray>): INDArray =
        if (precision == DataType.FLOAT) {
            Nd4j.createFromArray(Array(values.size) { row -> FloatArray(values[row].size) { values[row][it].toFloat() } })
        } else {
            Nd4j.createFromArray(values)
        }

    private fun initializeVectors(entityCount: Int): INDArray {
        val dimension = hostVectors.first().size.toLong()
        val values = Nd4j.createUninitialized(precision, longArrayOf(hostVectors.size.toLong(), dimension), 'c')
        val initializationWorkspace = Nd4j.getWorkspaceManager().createNewWorkspace(workspaceConfiguration)
        try {
            fun initializeBlock(start: Int, end: Int, bound: Double, normalize: Boolean) {
                val rows = values.get(NDArrayIndex.interval(start.toLong(), end.toLong()), NDArrayIndex.all())
                val deviation = 1.0 / dimension
                Nd4j.randn(rows).muli(deviation)
                // Resample out-of-range values to match the original truncated
                // Gaussian distribution, rather than clipping its tails.
                do {
                    val retry = initializationWorkspace.notifyScopeEntered().use {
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
                if (normalize) {
                    initializationWorkspace.notifyScopeEntered().use {
                        rows.diviColumnVector(Transforms.max(rows.norm2(1), 1.0))
                    }
                }
            }
            fun initialize(start: Int, end: Int, bound: Double, normalize: Boolean) {
                // Bound the temporary random/mask arrays for large embeddings.
                for (offset in start until end step 8192) {
                    initializeBlock(offset, offset + minOf(8192, end - offset), bound, normalize)
                }
            }
            // Original entities are first; predicate-only TransU rows retain
            // their relation initialization and overlapping rows are generated once.
            initialize(0, entityCount, 6.0 / sqrt(dimension.toDouble()), true)
            initialize(entityCount, hostVectors.size, 1.0, false)
        } finally {
            initializationWorkspace.destroyWorkspace()
        }
        return values
    }

    private fun initializeMatrices(): List<INDArray> {
        if (projections.isEmpty()) return emptyList()
        val dimension = hostVectors.first().size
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
        return entityRows?.let { ops.gather(it, endpointIds, 0) } ?: endpointIds
    }

    private fun compact(ids: INDArray): Pair<INDArray, INDArray> {
        val unique = Unique()
        unique.addInputArgument(ids)
        val shapes = unique.calculateOutputShape()
        val rowIndices = Nd4j.create(shapes[0])
        val inverse = Nd4j.create(shapes[1])
        unique.addOutputArgument(rowIndices, inverse)
        Nd4j.exec(unique)
        return rowIndices to inverse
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
            val parameterCount = hostVectors.size.toLong()
            val endpoints = batches.map { endpointRows(it.samples) }
            // Encode the batch number in a 64-bit key. Unique preserves first
            // appearance order, so each batch's compact rows are consecutive.
            // Shape inference and duplicate removal run only once per window.
            val keys = batches.mapIndexed { index, batch ->
                Nd4j.concat(0, endpoints[index], Nd4j.createFromArray(relationRows[batch.relation]))
                    .castTo(DataType.LONG).addi(index * parameterCount)
            }
            val (uniqueKeys, inverse) = compact(Nd4j.concat(0, *keys.toTypedArray()))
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
        val (rowIndices, inverse) = compact(Nd4j.concat(0, endpoints, Nd4j.createFromArray(relationRows[relation])))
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
        Nd4j.getExecutioner().commit()
        val learnedVectors = vectors.toDoubleMatrix()
        for ((id, vector) in hostVectors.withIndex()) learnedVectors[id].copyInto(vector)
        for ((id, matrix) in matrices.withIndex()) projections[id] = matrix.toDoubleMatrix()
    }

    override fun close() {
        workspace.destroyWorkspace()
        windowWorkspace.destroyWorkspace()
        totalLoss.close()
        entityRows?.close()
        matrices.forEach { it.close() }
        vectors.close()
    }
}
