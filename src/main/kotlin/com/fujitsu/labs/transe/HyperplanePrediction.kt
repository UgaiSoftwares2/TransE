package com.fujitsu.labs.transe

import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.linalg.indexing.NDArrayIndex

/** Block scoring with relation-specific hyperplanes; distances retain model semantics. */
internal class HyperplanePrediction(
    entities: Array<DoubleArray>,
    relations: Array<DoubleArray>,
    normals: Array<DoubleArray>,
    private val entityNames: Map<Int, String>,
    private val relationNames: Map<Int, String>,
    private val l1: Boolean,
) {
    private val entities = Nd4j.createFromArray(entities)
    private val relations = Nd4j.createFromArray(relations)
    private val normals = Nd4j.createFromArray(normals)

    private fun projectDifference(difference: INDArray, normal: INDArray): INDArray =
        difference.sub(difference.mmul(normal.transpose()).mmul(normal))

    private fun rank(names: Map<Int, String>, residuals: (Int, Int) -> INDArray): Map<String, Double> {
        val scores = mutableListOf<Pair<String, Double>>()
        for (start in 0 until names.size step 8192) {
            val end = minOf(start + 8192, names.size)
            val residual = residuals(start, end)
            val distances = if (l1) residual.norm1(1) else residual.mul(residual).sum(1)
            val values = distances.toDoubleVector()
            for (i in start until end) scores.add(names.getValue(i) to values[i - start])
        }
        return scores.sortedBy { it.second }.toMap()
    }

    private fun block(matrix: INDArray, start: Int, end: Int): INDArray =
        matrix.get(NDArrayIndex.interval(start.toLong(), end.toLong()), NDArrayIndex.all())

    fun heads(relation: Int, tail: Int): Map<String, Double> = rank(entityNames) { start, end ->
        val difference = block(entities, start, end).subRowVector(entities.getRow(tail.toLong()))
        projectDifference(difference, normals.getRow(relation.toLong(), true))
            .addiRowVector(relations.getRow(relation.toLong()))
    }

    fun tails(head: Int, relation: Int): Map<String, Double> = rank(entityNames) { start, end ->
        val difference = block(entities, start, end).subRowVector(entities.getRow(head.toLong())).negi()
        projectDifference(difference, normals.getRow(relation.toLong(), true))
            .addiRowVector(relations.getRow(relation.toLong()))
    }

    fun relations(head: Int, tail: Int): Map<String, Double> = rank(relationNames) { start, end ->
        val normal = block(normals, start, end)
        val difference = entities.getRow(head.toLong(), true).sub(entities.getRow(tail.toLong(), true))
        val component = normal.mmul(difference.transpose())
        normal.mulColumnVector(component).negi().addiRowVector(difference)
            .addi(block(relations, start, end))
    }
}
