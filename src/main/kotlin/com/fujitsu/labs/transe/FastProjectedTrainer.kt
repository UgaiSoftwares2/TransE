package com.fujitsu.labs.transe

import java.util.SplittableRandom
import kotlin.math.abs

/**
 * Fast-TransX TransD, TransH and TransR use a read-only batch snapshot and a
 * shared update buffer. Each worker has private residual scratch space.
 */
internal class FastProjectedTrainer(
    private val model: Model,
    entityCount: Int,
    relationCount: Int,
    triples: List<TrainingTriple>,
    dimension: Int,
    relationDimension: Int,
    rate: Double,
    margin: Double,
    bernoulli: Boolean,
) : FastTransXTrainer(entityCount, relationCount, triples, dimension, relationDimension, rate, margin, bernoulli) {
    enum class Model { TRANSD, TRANSH, TRANSR }

    private var entityProjection = FloatArray(0)
    private var relationProjection = FloatArray(0)
    private var updatedEntities = FloatArray(0)
    private var updatedRelations = FloatArray(0)
    private var updatedEntityProjection = FloatArray(0)
    private var updatedRelationProjection = FloatArray(0)

    private val residualWidth = relationDimension + 2
    override val scratchSize: Int get() = 2 * residualWidth

    override fun initializeVectors(random: SplittableRandom) {
        super.initializeVectors(random)
        when (model) {
            Model.TRANSD -> {
                entityProjection = randomRows(entityCount, dimension, random)
                relationProjection = randomRows(relationCount, relationDimension, random)
                for (h in 0 until entityCount) normalize(entityProjection, h * dimension, dimension)
                for (r in 0 until relationCount) normalize(relationProjection, r * relationDimension, relationDimension)
            }
            Model.TRANSH -> {
                relationProjection = randomRows(relationCount, dimension, random, bound = 1.0)
                for (r in 0 until relationCount) normalize(relationProjection, r * dimension, dimension, unit = true)
            }
            Model.TRANSR -> {
                val stride = Math.multiplyExact(dimension, relationDimension)
                relationProjection = FloatArray(Math.multiplyExact(relationCount, stride)) { index ->
                    val coordinate = index % stride
                    if (coordinate / dimension == coordinate % dimension) 1.0f else 0.0f
                }
            }
        }
        updatedEntities = entities.copyOf()
        updatedRelations = translations.copyOf()
        updatedEntityProjection = entityProjection.copyOf()
        updatedRelationProjection = relationProjection.copyOf()
    }

    override fun finishBatch() {
        updatedEntities.copyInto(entities)
        updatedRelations.copyInto(translations)
        updatedEntityProjection.copyInto(entityProjection)
        updatedRelationProjection.copyInto(relationProjection)
    }

    override fun update(
        head: Int,
        relation: Int,
        tail: Int,
        replacement: Int,
        replaceTail: Boolean,
        scratch: FloatArray,
    ): Double {
        val h = head * dimension
        val t = tail * dimension
        val r = relation * relationDimension
        val alternate = replacement * dimension
        val nh = if (replaceTail) h else alternate
        val nt = if (replaceTail) alternate else t
        val positive = residual(h, r, t, scratch, 0)
        val negative = residual(nh, r, nt, scratch, residualWidth)
        val hinge = margin + positive - negative
        if (hinge > 0.0f) {
            gradient(h, r, t, scratch, 0, -step)
            gradient(nh, r, nt, scratch, residualWidth, step)
        }
        normalize(updatedRelations, r, relationDimension)
        normalize(updatedEntities, h, dimension)
        if (t != h) normalize(updatedEntities, t, dimension)
        if (alternate != h && alternate != t) normalize(updatedEntities, alternate, dimension)
        when (model) {
            Model.TRANSH -> normalize(updatedRelationProjection, r, dimension, unit = true)
            Model.TRANSD -> {
                constrainD(h, r)
                if (t != h) constrainD(t, r)
                if (alternate != h && alternate != t) constrainD(alternate, r)
            }
            Model.TRANSR -> {
                constrainR(h, r)
                if (t != h) constrainR(t, r)
                if (alternate != h && alternate != t) constrainR(alternate, r)
            }
        }
        return hinge.coerceAtLeast(0.0f).toDouble()
    }

    private fun residual(h: Int, r: Int, t: Int, scratch: FloatArray, start: Int): Float =
        when (model) {
            Model.TRANSH, Model.TRANSD -> projectedResidual(h, r, t, scratch, start)
            Model.TRANSR -> matrixResidual(h, r, t, scratch, start)
        }

    private fun projectedResidual(h: Int, r: Int, t: Int, scratch: FloatArray, start: Int): Float {
        val projection = if (model == Model.TRANSH) relationProjection else entityProjection
        val hp = if (model == Model.TRANSH) r else h
        val tp = if (model == Model.TRANSH) r else t
        var hDot = 0.0f
        var tDot = 0.0f
        for (i in 0 until dimension) {
            hDot += entities[h + i] * projection[hp + i]
            tDot += entities[t + i] * projection[tp + i]
        }
        scratch[start + relationDimension] = hDot
        scratch[start + relationDimension + 1] = tDot
        val direction = if (model == Model.TRANSH) -1.0f else 1.0f
        var sum = 0.0f
        for (i in 0 until relationDimension) {
            val raw = if (i < dimension) entities[t + i] - entities[h + i] else 0.0f
            val value = raw + direction * (tDot - hDot) * relationProjection[r + i] - translations[r + i]
            scratch[start + i] = value
            sum += abs(value)
        }
        return sum
    }

    private fun matrixResidual(h: Int, r: Int, t: Int, scratch: FloatArray, start: Int): Float {
        var sum = 0.0f
        var row = r * dimension
        for (i in 0 until relationDimension) {
            var projectedHead = 0.0f
            var projectedTail = 0.0f
            for (j in 0 until dimension) {
                val weight = relationProjection[row + j]
                projectedHead += weight * entities[h + j]
                projectedTail += weight * entities[t + j]
            }
            val value = projectedTail - projectedHead - translations[r + i]
            scratch[start + i] = value
            sum += abs(value)
            row += dimension
        }
        return sum
    }

    private fun gradient(h: Int, r: Int, t: Int, scratch: FloatArray, start: Int, signedRate: Float) {
        when (model) {
            Model.TRANSH -> gradientH(h, r, t, scratch, start, signedRate)
            Model.TRANSD -> gradientD(h, r, t, scratch, start, signedRate)
            Model.TRANSR -> gradientR(h, r, t, scratch, start, signedRate)
        }
    }

    private fun gradientH(h: Int, r: Int, t: Int, scratch: FloatArray, start: Int, signedRate: Float) {
        val hDot = scratch[start + relationDimension]
        val tDot = scratch[start + relationDimension + 1]
        var normalGradient = 0.0f
        for (i in 0 until dimension) {
            val x = if (scratch[start + i] > 0.0f) signedRate else -signedRate
            normalGradient += x * relationProjection[r + i]
            updatedRelations[r + i] -= x
            updatedEntities[h + i] -= x
            updatedEntities[t + i] += x
            updatedRelationProjection[r + i] += x * (hDot - tDot)
        }
        for (i in 0 until dimension) {
            updatedRelationProjection[r + i] += normalGradient * (entities[h + i] - entities[t + i])
        }
    }

    private fun gradientD(h: Int, r: Int, t: Int, scratch: FloatArray, start: Int, signedRate: Float) {
        val hDot = scratch[start + relationDimension]
        val tDot = scratch[start + relationDimension + 1]
        var projectionGradient = 0.0f
        for (i in 0 until relationDimension) {
            val x = if (scratch[start + i] > 0.0f) signedRate else -signedRate
            projectionGradient += x * relationProjection[r + i]
            updatedRelationProjection[r + i] += x * (tDot - hDot)
            updatedRelations[r + i] -= x
            if (i < dimension) {
                updatedEntities[h + i] -= x
                updatedEntities[t + i] += x
            }
        }
        for (i in 0 until dimension) {
            updatedEntities[h + i] -= projectionGradient * entityProjection[h + i]
            updatedEntityProjection[h + i] -= projectionGradient * entities[h + i]
            updatedEntities[t + i] += projectionGradient * entityProjection[t + i]
            updatedEntityProjection[t + i] += projectionGradient * entities[t + i]
        }
    }

    private fun gradientR(h: Int, r: Int, t: Int, scratch: FloatArray, start: Int, signedRate: Float) {
        var row = r * dimension
        for (i in 0 until relationDimension) {
            val x = if (scratch[start + i] > 0.0f) signedRate else -signedRate
            for (j in 0 until dimension) {
                updatedRelationProjection[row + j] -= x * (entities[h + j] - entities[t + j])
                val weight = relationProjection[row + j]
                updatedEntities[h + j] -= x * weight
                updatedEntities[t + j] += x * weight
            }
            updatedRelations[r + i] -= x
            row += dimension
        }
    }

    // The original Fast-TransX projection penalties act on the update buffer.
    private fun constrainD(h: Int, r: Int) {
        var dot = 0.0f
        for (i in 0 until dimension) dot += updatedEntities[h + i] * updatedEntityProjection[h + i]
        var squared = 0.0f
        var projectionGradient = 0.0f
        for (i in 0 until relationDimension) {
            val value = dot * updatedRelationProjection[r + i] + if (i < dimension) updatedEntities[h + i] else 0.0f
            squared += value * value
            projectionGradient += 2.0f * value * updatedRelationProjection[r + i]
        }
        if (squared <= 1.0f) return
        for (i in 0 until relationDimension) {
            val value = dot * updatedRelationProjection[r + i] + if (i < dimension) updatedEntities[h + i] else 0.0f
            val correction = 2.0f * step * value
            updatedRelationProjection[r + i] -= correction * dot
            if (i < dimension) updatedEntities[h + i] -= correction
        }
        val correction = step * projectionGradient
        for (i in 0 until dimension) {
            updatedEntities[h + i] -= correction * updatedEntityProjection[h + i]
            updatedEntityProjection[h + i] -= correction * updatedEntities[h + i]
        }
    }

    private fun constrainR(h: Int, r: Int) {
        val matrix = r * dimension
        var squared = 0.0f
        var row = matrix
        repeat(relationDimension) {
            var projected = 0.0f
            for (j in 0 until dimension) projected += updatedRelationProjection[row + j] * updatedEntities[h + j]
            squared += projected * projected
            row += dimension
        }
        if (squared <= 1.0f) return
        row = matrix
        repeat(relationDimension) {
            var projected = 0.0f
            for (j in 0 until dimension) projected += updatedRelationProjection[row + j] * updatedEntities[h + j]
            val correction = 2.0f * step * projected
            for (j in 0 until dimension) {
                updatedRelationProjection[row + j] -= correction * updatedEntities[h + j]
                updatedEntities[h + j] -= correction * updatedRelationProjection[row + j]
            }
            row += dimension
        }
    }

    fun entityProjectionVectors(): Array<DoubleArray> = rows(entityProjection, entityCount, dimension)

    fun relationProjectionVectors(): Array<DoubleArray> = rows(relationProjection, relationCount, relationDimension)

    /** Existing TransR files store a[relation][entityDimension][relationDimension]. */
    fun relationMatrices(): Array<Array<DoubleArray>> =
        Array(relationCount) { r ->
            Array(dimension) { j ->
                DoubleArray(relationDimension) { i -> relationProjection[(r * relationDimension + i) * dimension + j].toDouble() }
            }
        }
}
