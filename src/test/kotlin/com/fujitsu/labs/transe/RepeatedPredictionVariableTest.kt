package com.fujitsu.labs.transe

import org.apache.jena.rdf.model.ModelFactory
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.nd4j.linalg.factory.Nd4j

class RepeatedPredictionVariableTest {
    @Test
    fun predictionsStayWithTheirOwnQueryRows() {
        val model = TransE()
        model.entityNdMap0 =
            mapOf("A" to Nd4j.create(doubleArrayOf(0.0)), "B" to Nd4j.create(doubleArrayOf(1.0)), "C" to Nd4j.create(doubleArrayOf(2.0)))
        model.relationNdMap0 = mapOf("r" to Nd4j.create(doubleArrayOf(1.0)))
        val expressions = mutableListOf(Exp("A", "r", "X", "X", "tail", 0.1), Exp("B", "r", "X", "X", "tail", 0.1))
        val extended = ExtendedModel(model, ModelFactory.createDefaultModel(), expressions)
        val graph = extended.model
        assertEquals(2L, graph.size())
        assertTrue(graph.contains(graph.createResource("A"), graph.createProperty("r"), graph.createResource("B")))
        assertTrue(graph.contains(graph.createResource("B"), graph.createProperty("r"), graph.createResource("C")))
        assertEquals(setOf("B", "C"), extended.predictMap.getValue("X").keys)
        org.apache.jena.query.QueryExecutionFactory.create(
            "SELECT * WHERE { <A> <r> ?X . <B> <r> ?X . }",
            graph,
        ).use { assertTrue(!it.execSelect().hasNext()) }
    }
}
