package com.fujitsu.labs.transe

import kotlin.math.pow
import kotlin.math.sqrt

/** Adam over embedding rows, with one step per participating parameter. */
internal class SparseAdam(
    private val rate: Double,
) {
    private class State(
        size: Int,
    ) {
        val first = DoubleArray(size)
        val second = DoubleArray(size)
        var step = 0
    }

    private val states = mutableMapOf<DoubleArray, State>()

    fun update(
        vector: DoubleArray,
        gradient: DoubleArray,
        scale: Double = 1.0,
    ) {
        val state = states.getOrPut(vector) { State(vector.size) }
        state.step++
        val firstCorrection = 1.0 - 0.9.pow(state.step)
        val secondCorrection = 1.0 - 0.999.pow(state.step)
        for (i in vector.indices) {
            val g = gradient[i] * scale
            state.first[i] = 0.9 * state.first[i] + 0.1 * g
            state.second[i] = 0.999 * state.second[i] + 0.001 * g * g
            vector[i] -= rate * (state.first[i] / firstCorrection) / (sqrt(state.second[i] / secondCorrection) + 1e-8)
        }
    }

    fun reset() = states.clear()
}
