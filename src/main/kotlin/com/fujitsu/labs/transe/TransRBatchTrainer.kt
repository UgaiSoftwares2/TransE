package com.fujitsu.labs.transe

import org.nd4j.linalg.api.buffer.DataType
import org.nd4j.linalg.api.memory.conf.WorkspaceConfiguration
import org.nd4j.linalg.api.memory.enums.LearningPolicy
import org.nd4j.linalg.api.memory.enums.SpillPolicy
import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.api.ops.impl.scatter.ScatterUpdate.UpdateOp
import org.nd4j.linalg.api.ops.impl.transforms.custom.Unique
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
    private val vectors = upload(hostVectors.toTypedArray())
    private val matrices = projections.map { upload(it) }
    private val totalLoss = Nd4j.zeros(precision, 1L)
    private val ops = NDBase()
    private val workspace =
        Nd4j.getWorkspaceManager().createNewWorkspace(
            WorkspaceConfiguration.builder()
                .policyLearning(LearningPolicy.OVER_TIME)
                .cyclesBeforeInitialization(3)
                .policySpill(SpillPolicy.REALLOCATE)
                .build(),
        )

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

    private fun trainDevice(relation: Int, samples: TransRDeviceSamples) {
        val size = samples.heads.length()
        val endpointIds = Nd4j.concat(0, samples.heads, samples.negativeHeads, samples.tails, samples.negativeTails)
        val endpoints = entityRows?.let { ops.gather(it, endpointIds, 0) } ?: endpointIds
        val relationRow = relationRows[relation]
        // Compress sampled parameters on the backend, including relation
        // rows shared with entities in TransU. Unique's dynamic output
        // shapes must be allocated explicitly in ND4J 1.0.0-M2.1.
        val unique = Unique()
        unique.addInputArgument(Nd4j.concat(0, endpoints, Nd4j.createFromArray(relationRow)))
        val shapes = unique.calculateOutputShape()
        val rowIndices = Nd4j.create(shapes[0])
        val inverse = Nd4j.create(shapes[1])
        unique.addOutputArgument(rowIndices, inverse)
        Nd4j.exec(unique)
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
        val positiveResidual = residuals.get(NDArrayIndex.interval(0, size), NDArrayIndex.all())
        val negativeResidual = residuals.get(NDArrayIndex.interval(size, 2 * size), NDArrayIndex.all())
        val losses = distance(positiveResidual).subi(distance(negativeResidual)).addi(margin)
        totalLoss.addi(Transforms.relu(losses).sum(0))
        val active = losses.gt(0.0).castTo(precision).reshape(size, 1L)
        val p = gradient(positiveResidual).muliColumnVector(active)
        val q = gradient(negativeResidual).muliColumnVector(active)

        // Positives and negatives share a GEMM; multiplication by the
        // transposed incidence matrix accumulates repeated parameter rows.
        val signedGradients = Nd4j.concat(0, p, q.neg())
        val vectorGradient = sampleIncidence.transpose().mmul(signedGradients).mmul(matrix.transpose())
        val translationGradient = signedGradients.sum(0).reshape(1L, matrix.columns().toLong())
        vectorGradient.addi(relationMask.mmul(translationGradient))
        val matrixGradient = differences.transpose().mmul(signedGradients)
        val step = rate / size
        parameters.subi(vectorGradient.muli(step))
        matrix.subi(matrixGradient.muli(step))

        // Project the updated parameters onto the unit ball, including
        // the projected entity norm constraint ||e M_r|| <= 1.
        parameters.diviColumnVector(Transforms.max(parameters.norm2(1), 1.0))
        val projectedScale = Transforms.max(parameters.mmul(matrix).norm2(1), 1.0)
            .reshape(rows.toLong(), 1L).subi(1.0).muli(participants).addi(1.0)
        parameters.diviColumnVector(projectedScale)
        Nd4j.scatterUpdate(UpdateOp.ASSIGN, vectors, rowIndices, parameters, 1)
        Nd4j.getExecutioner().commit()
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
        totalLoss.close()
        entityRows?.close()
        matrices.forEach { it.close() }
        vectors.close()
    }
}
