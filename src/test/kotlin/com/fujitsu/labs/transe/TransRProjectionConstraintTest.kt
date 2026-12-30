package com.fujitsu.labs.transe

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.file.Files
import java.util.BitSet
import java.util.SplittableRandom
import kotlin.math.sqrt

class TransRProjectionConstraintTest {
    @Test
    fun groupedConstraintsMatchSequentialProjectionsWithSharedRows() {
        val params = Files.createTempFile("transr-constraints", ".properties")
        try {
            val random = SplittableRandom(42)
            // Enough independent parameter rows to exercise all eight workers.
            val uniqueRows = Array(2048) { DoubleArray(3) { random.nextDouble(-3.0, 3.0) } }
            val entityIds = IntArray(2304) { it % uniqueRows.size }
            val matrices = Array(4) { Array(3) { DoubleArray(2) { random.nextDouble(-4.0, 4.0) } } }
            val relations = Array(4) { DoubleArray(2) { random.nextDouble(-3.0, 3.0) } }
            val endpoints =
                (0 until matrices.size).associateWith { r ->
                    BitSet(entityIds.size).apply {
                        // Leave relation 3 empty, and some entities untouched by every relation.
                        if (r != 3) {
                            for (e in entityIds.indices) {
                                if (entityIds[e] % 11 != 0 && (e + r) % 3 != 0) set(e)
                            }
                        }
                    }
                }
            val expectedUnique = Array(uniqueRows.size) { uniqueRows[it].copyOf() }
            val expectedEntities = Array(entityIds.size) { expectedUnique[entityIds[it]] }
            val expectedRelations = Array(relations.size) { relations[it].copyOf() }
            for ((r, ids) in endpoints) {
                normalize(expectedRelations[r])
                var entity = ids.nextSetBit(0)
                while (entity >= 0) {
                    val vector = expectedEntities[entity]
                    normalize(vector)
                    val length = sqrt(projectedSquaredNorm(vector, matrices[r]))
                    if (length > 1.0) for (i in vector.indices) vector[i] /= length
                    entity = ids.nextSetBit(entity + 1)
                }
            }
            for (threads in listOf(1, 8)) {
                Files
                    .writeString(
                        params,
                        "n=3\ntransr.relationDimension=2\nrate=0.001\nmargin=1\nmethod=0\nl1Flag=true\nnbatches=1\nnepoch=0\nthreads=$threads\n",
                    )
                val model = TransR(params.toString())
                val actualUnique = Array(uniqueRows.size) { uniqueRows[it].copyOf() }
                val actualEntities = Array(entityIds.size) { actualUnique[entityIds[it]] }
                val actualMatrices = Array(matrices.size) { r -> Array(3) { matrices[r][it].copyOf() } }
                model.entityVec = actualEntities
                model.relationVec = Array(relations.size) { relations[it].copyOf() }
                TransR::class.java
                    .getDeclaredField("trainingEntities")
                    .apply { isAccessible = true }
                    .set(model, actualEntities)
                TransR::class.java
                    .getDeclaredField("a")
                    .apply { isAccessible = true }
                    .set(model, actualMatrices)
                model.enforceConstraints(endpoints)
                for (i in expectedUnique.indices) assertArrayEquals(expectedUnique[i], actualUnique[i], 1e-12)
                for (r in relations.indices) {
                    assertArrayEquals(expectedRelations[r], model.relationVec[r], 1e-12)
                    for (row in matrices[r].indices) assertArrayEquals(matrices[r][row], actualMatrices[r][row], 0.0)
                    var entity = endpoints.getValue(r).nextSetBit(0)
                    while (entity >= 0) {
                        val vector = actualEntities[entity]
                        assertTrue(vector.sumOf { it * it } <= 1.0 + 1e-12)
                        assertTrue(projectedSquaredNorm(vector, actualMatrices[r]) <= 1.0 + 1e-12)
                        entity = endpoints.getValue(r).nextSetBit(entity + 1)
                    }
                }
            }
        } finally {
            Files.deleteIfExists(params)
        }
    }

    private fun normalize(vector: DoubleArray) {
        val length = sqrt(vector.sumOf { it * it })
        if (length > 1.0) for (i in vector.indices) vector[i] /= length
    }

    private fun projectedSquaredNorm(
        vector: DoubleArray,
        matrix: Array<DoubleArray>,
    ): Double =
        matrix[0].indices.sumOf { column ->
            val projected = vector.indices.sumOf { row -> vector[row] * matrix[row][column] }
            projected * projected
        }
}
