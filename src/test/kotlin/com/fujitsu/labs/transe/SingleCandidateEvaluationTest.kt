package com.fujitsu.labs.transe

import org.junit.Assert.assertEquals
import org.junit.Test
import org.nd4j.linalg.factory.Nd4j

class SingleCandidateEvaluationTest {
    @Test
    fun singleCandidateRanksFirst() {
        val model = TransE()
        val triples = listOf(Triple("A", "A", "r"))
        model.prepare(listOf("A"), listOf("r"), triples)
        model.entityNdMap0 = mapOf("A" to Nd4j.create(doubleArrayOf(0.0, 0.0)))
        model.relationNdMap0 = mapOf("r" to Nd4j.create(doubleArrayOf(0.0, 0.0)))
        assertEquals(1.0, Evaluater().evalHead(triples, model), 0.0)
    }

    @Test
    fun noEvaluableCandidatesReturnsNaN() {
        val model = org.mockito.Mockito.mock(Embedding::class.java)
        for ((field, value) in listOf("entity2id" to mutableMapOf("A" to 0), "relation2id" to mutableMapOf("r" to 0))) {
            Embedding::class.java.getDeclaredField(field).apply { isAccessible = true }.set(model, value)
        }
        org.mockito.Mockito.`when`(model.predictHead0("r", "A")).thenReturn(emptyMap())
        org.junit.Assert.assertTrue(Evaluater().evalHead(listOf(Triple("A", "A", "r")), model).isNaN())
    }
}
