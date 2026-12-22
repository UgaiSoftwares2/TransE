package com.fujitsu.labs.transe

import kotlin.math.abs

internal fun hyperplaneDistance(
    head: DoubleArray,
    tail: DoubleArray,
    translation: DoubleArray,
    normal: DoubleArray,
    l1: Boolean,
): Double {
    var projection = 0.0
    for (i in head.indices) projection += (head[i] - tail[i]) * normal[i]
    var distance = 0.0
    for (i in head.indices) {
        val residual = head[i] - tail[i] - projection * normal[i] + translation[i]
        distance += if (l1) abs(residual) else residual * residual
    }
    return distance
}
