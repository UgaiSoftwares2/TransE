package com.fujitsu.labs.transe

import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.indexing.NDArrayIndex

/** The ComplEx score is linear in each of the three argument vectors. */
internal class ComplexPrediction(
    entities: Array<DoubleArray>,
    relations: Array<DoubleArray>,
    entityNames: Map<Int, String>,
    relationNames: Map<Int, String>,
    private val entityIds: Map<String, Int>,
    private val relationIds: Map<String, Int>,
) {
    private val entityTable = GpuPredictionTable(entities, entityNames)
    private val relationTable = GpuPredictionTable(relations, relationNames)

    private fun rank(table: GpuPredictionTable, ids: Map<String, Int>, query: INDArray): Map<String, Double> {
        val scores = mutableListOf<Pair<String, Double>>()
        for (start in table.names.indices step 8192) {
            val end = minOf(start + 8192, table.names.size)
            val rows = table.values.get(NDArrayIndex.interval(start.toLong(), end.toLong()), NDArrayIndex.all())
            val distances = rows.mmul(query.transpose()).negi().toDoubleVector()
            for (i in start until end) {
                val name = table.names[i]
                if (ids[name] == i) scores.add(name to distances[i - start])
            }
        }
        return scores.sortedBy { it.second }.toMap()
    }

    fun heads(relation: Int, tail: Int): Map<String, Double> {
        val r = ComplexRows(relationTable.values.getRow(relation.toLong(), true))
        val t = ComplexRows(entityTable.values.getRow(tail.toLong(), true))
        return rank(entityTable, entityIds, r.conjugateProduct(t))
    }

    fun tails(head: Int, relation: Int): Map<String, Double> {
        val h = ComplexRows(entityTable.values.getRow(head.toLong(), true))
        val r = ComplexRows(relationTable.values.getRow(relation.toLong(), true))
        return rank(entityTable, entityIds, h.multiply(r))
    }

    fun relations(head: Int, tail: Int): Map<String, Double> {
        val h = ComplexRows(entityTable.values.getRow(head.toLong(), true))
        val t = ComplexRows(entityTable.values.getRow(tail.toLong(), true))
        return rank(relationTable, relationIds, h.conjugateProduct(t))
    }
}
