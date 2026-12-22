package com.fujitsu.labs.transe

import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.linalg.indexing.NDArrayIndex

/** A dense backend matrix and the named row views exposed by the existing API. */
internal class GpuPredictionTable(vectors: Array<DoubleArray>, ids: Map<Int, String>) {
    val values: INDArray = Nd4j.create(vectors)
    val names = vectors.indices.map { ids.getValue(it) }
    val rows = names.withIndex().associate { (index, name) -> name to values.getRow(index.toLong(), true) }
}

internal fun scorePredictionRows(
    candidates: Map<String, INDArray>,
    cachedTable: GpuPredictionTable?,
    target: INDArray,
    projection: INDArray? = null,
    l1: Boolean = false,
    squaredL2: Boolean = false,
): Map<String, Double> {
    val table = cachedTable?.takeIf { it.rows === candidates }
    val names = table?.names ?: candidates.keys.toList()
    val scores = mutableListOf<Pair<String, Double>>()
    for (start in names.indices step 8192) {
        val end = minOf(start + 8192, names.size)
        val block = table?.values?.get(NDArrayIndex.interval(start.toLong(), end.toLong()), NDArrayIndex.all())
            ?: Nd4j.vstack(names.subList(start, end).map { candidates.getValue(it) })
        val residual = if (projection == null) block.subRowVector(target) else block.mmul(projection).subiRowVector(target)
        val distances = (if (l1) residual.norm1(1) else if (squaredL2) residual.mul(residual).sum(1) else residual.norm2(1)).toDoubleVector()
        for (index in start until end) scores.add(names[index] to distances[index - start])
    }
    // Full ranking is faster on the CPU with the current ND4J CUDA backend.
    return scores.sortedBy { it.second }.toMap()
}
