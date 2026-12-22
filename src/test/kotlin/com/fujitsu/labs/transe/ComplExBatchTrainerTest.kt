package com.fujitsu.labs.transe

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test
import org.nd4j.linalg.api.buffer.DataType
import org.nd4j.linalg.factory.Nd4j
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln1p
import kotlin.math.sqrt

class ComplExBatchTrainerTest {
    @Test
    fun sharedBatchedAdaGradMatchesNumericalGradientAndRetainsAccumulators() {
        for (precision in listOf(DataType.DOUBLE, DataType.FLOAT)) {
            for (extra in listOf(2, 16)) {
                val entities = arrayOf(doubleArrayOf(0.2, -0.3), doubleArrayOf(0.4, 0.1)) +
                    Array(extra) { doubleArrayOf(0.1, 0.2) }
                val relations = arrayOf(entities[0], doubleArrayOf(-0.1, 0.5))
                val parameters = (entities.asList() + relations.asList()).distinct()
                val squares = parameters.map { DoubleArray(it.size) }
                val weight = 0.03
                val epsilon = 1e-8
                val rate = 0.01
                // The second positive has no available negative.
                val examples = listOf(
                    Triple(0, 1, 0) to 1.0,
                    Triple(1, 0, 1) to 1.0,
                    Triple(1, 1, 0) to -1.0,
                )
                fun objective(includeRegularization: Boolean): Double = examples.sumOf { (triple, label) ->
                    val h = entities[triple.first]
                    val t = entities[triple.second]
                    val r = relations[triple.third]
                    val score = (h[0] * r[0] - h[1] * r[1]) * t[0] + (h[1] * r[0] + h[0] * r[1]) * t[1]
                    val signed = label * score
                    val loss = maxOf(0.0, -signed) + ln1p(exp(-abs(signed)))
                    loss + if (includeRegularization) weight / 2 * listOf(h, t, r).sumOf { v -> v.sumOf { it * it } } else 0.0
                }
                val batch = ComplExDeviceBatch(
                    Nd4j.createFromArray(0, 1),
                    TransRDeviceSamples(
                        Nd4j.createFromArray(0, 1), Nd4j.createFromArray(1, 0),
                        Nd4j.createFromArray(1, 1), Nd4j.createFromArray(1, 0),
                    ),
                    Nd4j.createFromArray(true, false),
                )
                try {
                    ComplExBatchTrainer(entities, relations, rate, weight, epsilon, precision).use { trainer ->
                        repeat(2) {
                            val loss = objective(false)
                            val gradients = parameters.map { vector ->
                                DoubleArray(vector.size) { i ->
                                    val old = vector[i]
                                    vector[i] = old + 1e-6
                                    val above = objective(true)
                                    vector[i] = old - 1e-6
                                    val below = objective(true)
                                    vector[i] = old
                                    (above - below) / 2e-6
                                }
                            }
                            val expected = parameters.mapIndexed { row, vector ->
                                DoubleArray(vector.size) { i ->
                                    val gradient = gradients[row][i]
                                    squares[row][i] += gradient * gradient
                                    vector[i] - rate * gradient / sqrt(squares[row][i] + epsilon)
                                }
                            }
                            trainer.resetLoss()
                            trainer.train(batch)
                            assertEquals(loss, trainer.loss(), 1e-5)
                            trainer.copyToHost()
                            for (row in parameters.indices) assertArrayEquals(expected[row], parameters[row], 1e-6)
                        }
                    }
                } finally {
                    val samples = batch.samples
                    listOf(batch.relations, batch.negativeMask, samples.heads, samples.tails, samples.negativeHeads, samples.negativeTails)
                        .forEach { it?.close() }
                }
            }
        }
    }
}
