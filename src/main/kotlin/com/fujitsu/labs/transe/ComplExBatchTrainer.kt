package com.fujitsu.labs.transe

import org.nd4j.linalg.api.buffer.DataType
import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.api.ops.impl.scatter.ScatterUpdate.UpdateOp
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.Axpy
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.linalg.factory.ops.NDBase
import org.nd4j.linalg.indexing.NDArrayIndex
import org.nd4j.linalg.ops.transforms.Transforms

/** Real and imaginary components occupy contiguous halves of each embedding row. */
internal class ComplexRows(values: INDArray) {
    private val dimension = values.size(1) / 2
    val real = values.get(NDArrayIndex.all(), NDArrayIndex.interval(0L, dimension))
    val imaginary = values.get(NDArrayIndex.all(), NDArrayIndex.interval(dimension, dimension * 2))

    fun multiply(other: ComplexRows): INDArray = Nd4j.concat(
        1, real.mul(other.real).subi(imaginary.mul(other.imaginary)),
        imaginary.mul(other.real).addi(real.mul(other.imaginary)),
    )

    /** Product of the conjugate of this vector with the other vector. */
    fun conjugateProduct(other: ComplexRows): INDArray = Nd4j.concat(
        1, real.mul(other.real).addi(imaginary.mul(other.imaginary)),
        real.mul(other.imaginary).subi(imaginary.mul(other.real)),
    )
}

/** Device-resident mini-batch logistic loss and AdaGrad with shared parameter rows. */
internal class ComplExBatchTrainer(
    entities: Array<DoubleArray>,
    relations: Array<DoubleArray>,
    private val rate: Double,
    private val regWeight: Double,
    private val epsilon: Double,
    private val precision: DataType,
) : AutoCloseable {
    private val embeddings = GpuEmbeddingParameters(entities, relations, precision, null)
    private val accumulators = Nd4j.zeros(precision, *embeddings.values.shape())
    private val relationRows = Nd4j.createFromArray(*embeddings.relationRows.toIntArray())
    private val totalLoss = Nd4j.zeros(precision, 1L)
    private val workspace = Nd4j.getWorkspaceManager().createNewWorkspace(gpuTrainingWorkspaceConfiguration())
    private val ops = NDBase()

    fun resetLoss() {
        totalLoss.assign(0.0)
    }

    fun loss(): Double = totalLoss.getDouble(0L)

    fun train(batch: ComplExDeviceBatch) {
        workspace.notifyScopeEntered().use {
            val size = batch.relations.length()
            val sample = batch.samples
            val negatives = batch.negativeSamples
            fun join(first: INDArray, rest: List<INDArray>): INDArray =
                if (rest.isEmpty()) first else Nd4j.concat(0, first, *rest.toTypedArray())
            val heads = embeddings.entityRows(join(sample.heads, negatives.map { it.negativeHeads }))
            val tails = embeddings.entityRows(join(sample.tails, negatives.map { it.negativeTails }))
            val relations = ops.gather(relationRows, join(batch.relations, negatives.map { batch.relations }), 0)
            val head = ops.gather(embeddings.values, heads, 0)
            val relation = ops.gather(embeddings.values, relations, 0)
            val tail = ops.gather(embeddings.values, tails, 0)
            val h = ComplexRows(head)
            val r = ComplexRows(relation)
            val t = ComplexRows(tail)
            val tailGradient = h.multiply(r)
            val score = rowDot(tailGradient, tail)
            val positive = Nd4j.ones(precision, size, 1L)
            val negativeLabel = positive.neg()
            val labels = join(positive, negatives.map { negativeLabel })
            val mask = batch.negativeMask?.let { valid -> join(positive, negatives.map { valid.castTo(precision).reshape(size, 1L) }) }
            val signedScore = score.muli(labels)
            val losses = Transforms.relu(signedScore.neg()).addi(
                Transforms.log1p(Transforms.exp(Transforms.abs(signedScore).negi()), true),
            )
            if (mask != null) losses.muli(mask)
            totalLoss.addi(losses.sum())
            val factor = Transforms.sigmoid(signedScore.neg()).muli(labels).negi()

            // Each occurrence contributes its regularizer, including repeated aliases.
            val headGradient = r.conjugateProduct(t)
            val relationGradient = h.conjugateProduct(t)
            headGradient.muliColumnVector(factor).addi(head.muli(regWeight))
            relationGradient.muliColumnVector(factor).addi(relation.muli(regWeight))
            tailGradient.muliColumnVector(factor).addi(tail.muli(regWeight))
            if (mask != null) {
                headGradient.muliColumnVector(mask)
                relationGradient.muliColumnVector(mask)
                tailGradient.muliColumnVector(mask)
            }
            val contributions = Nd4j.concat(0, headGradient, relationGradient, tailGradient)
            val ids = Nd4j.concat(0, heads, relations, tails)
            // When a batch is comparable to the parameter table, dense reduction
            // avoids the dynamic Unique operation and gather/scatter round trip.
            if (embeddings.rowCount <= ids.length() && epsilon > 0.0 && rate.isFinite()) {
                val gradient = ops.unsortedSegmentSum(contributions, ids.castTo(DataType.INT), embeddings.rowCount)
                update(embeddings.values, accumulators, gradient)
            } else {
                val (rows, inverse) = compactGpuRows(ids)
                val gradient = ops.unsortedSegmentSum(contributions, inverse.castTo(DataType.INT), rows.length().toInt())
                val parameters = ops.gather(embeddings.values, rows, 0)
                val squares = ops.gather(accumulators, rows, 0)
                update(parameters, squares, gradient)
                Nd4j.scatterUpdate(UpdateOp.ASSIGN, embeddings.values, rows, parameters, 1)
                Nd4j.scatterUpdate(UpdateOp.ASSIGN, accumulators, rows, squares, 1)
            }
        }
    }

    private fun update(parameters: INDArray, squares: INDArray, gradient: INDArray) {
        squares.addi(gradient.mul(gradient))
        val scaled = gradient.divi(Transforms.sqrt(squares.add(epsilon)))
        Nd4j.getExecutioner().exec(Axpy(scaled, parameters, parameters, -rate))
    }

    fun copyToHost() = embeddings.copyToHost()

    override fun close() {
        workspace.destroyWorkspace()
        totalLoss.close()
        relationRows.close()
        accumulators.close()
        embeddings.close()
    }
}
