package com.fujitsu.labs.transe

import org.apache.jena.rdf.model.ModelFactory
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.nd4j.linalg.factory.Nd4j

class RdfNodePredictionTest {
    @Test
    fun predictedObjectsRetainRdfNodeKinds() {
        val graph = ModelFactory.createDefaultModel()
        val subject = graph.createResource("http://example.org/A")
        val target = graph.createResource("http://example.org/B")
        val relation = graph.createProperty("http://example.org/r")
        val nodes =
            listOf(
                graph.createLiteral("plain"),
                graph.createLiteral("hello", "en"),
                graph.createTypedLiteral(42),
                graph.createResource(),
                graph.createLiteral("http://example.org/A"),
            )
        for (node in nodes) {
            graph.add(subject, relation, node)
            val identifier = rdfNodeIdentifiers(graph).getValue(node)
            val model = TransE()
            model.entityNdMap0 = mapOf(target.toString() to Nd4j.create(doubleArrayOf(0.0)), identifier to Nd4j.create(doubleArrayOf(1.0)))
            model.relationNdMap0 = mapOf(relation.toString() to Nd4j.create(doubleArrayOf(1.0)))
            val expr = Exp(target.toString(), relation.toString(), "X", "X", "tail", 0.1)
            val extended = ExtendedModel(model, graph, mutableListOf(expr)).model
            assertTrue(extended.contains(target, relation, node))
            assertEquals(graph.size() + 1, extended.size())
        }
    }
}
