package com.fujitsu.labs.transe

import com.opencsv.CSVWriter
import org.apache.jena.query.QueryExecutionFactory
import org.apache.jena.rdf.model.ModelFactory
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.nd4j.linalg.factory.Nd4j

class RdfNodePredictionTest {
    @Test
    fun queryFileUsesTheSameLiteralIdentifiersAsTraining() {
        val source = kotlin.io.path.createTempFile(suffix = ".ttl").toFile()
        val queryFile = kotlin.io.path.createTempFile(suffix = ".csv").toFile()
        source.deleteOnExit()
        queryFile.deleteOnExit()
        source.writeText(
            """@prefix ex: <http://example.org/> .
            ex:A ex:r "hello"@en , 42 .""",
        )
        val rdf = LoadRDF(source.path)
        val relation = "http://example.org/r"
        val subject = "http://example.org/A"
        val model = TransE()
        model.prepare(rdf.entities, rdf.relations, rdf.triples).run()
        CSVWriter(queryFile.writer()).use {
            it.writeNext(arrayOf("??H(100)", relation, "\"hello\"@en"))
            it.writeNext(arrayOf(subject, "??R(100)", "\"42\"^^<http://www.w3.org/2001/XMLSchema#integer>"))
        }
        val query = LoadQuery(queryFile.path)
        assertTrue(query.exps.all { it.tail in rdf.entities })
        val extended = ExtendedModel(model, rdf.model, query.exps)
        assertTrue(subject in extended.predictMap.getValue("H"))
        assertTrue(relation in extended.predictMap.getValue("R"))
        QueryExecutionFactory.create(query.getQueryString(), extended.model).use {
            assertTrue(it.execSelect().hasNext())
        }
        val fixed = LoadQuery(listOf(Triple(subject, relation, "\"hello\"@en")))
        QueryExecutionFactory.create(fixed.getQueryString(), rdf.model).use {
            assertTrue(it.execSelect().hasNext())
        }
    }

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

    @Test
    fun literalsRetainIdentifiersWhenUriIsAdded() {
        val graph = ModelFactory.createDefaultModel()
        val subject = graph.createResource("http://example.org/S")
        val relation = graph.createProperty("http://example.org/r")
        val literal = graph.createLiteral("http://example.org/A")
        graph.add(subject, relation, literal)
        val identifier = rdfNodeIdentifiers(graph).getValue(literal)
        graph.add(subject, relation, graph.createResource(literal.string))
        val identifiers = rdfNodeIdentifiers(graph)
        val model = TransE()
        model.entityNdMap0 = mapOf(subject.uri to Nd4j.create(doubleArrayOf(0.0)), identifier to Nd4j.create(doubleArrayOf(1.0)))
        model.relationNdMap0 = mapOf(relation.uri to Nd4j.create(doubleArrayOf(1.0)))
        val extended = ExtendedModel(model, graph, mutableListOf(Exp(subject.uri, relation.uri, "X", "X", "tail", 0.1)))
        assertEquals(setOf(identifier), extended.predictMap.getValue("X").keys)
        assertTrue(extended.model.contains(subject, relation, literal))
        assertEquals(identifier, identifiers.getValue(literal))
        assertTrue(identifier != identifiers.getValue(graph.createResource(literal.string)))
    }

    @Test
    fun reparsingAndLoadingPreservesNodeKinds() {
        val source = kotlin.io.path.createTempFile(suffix = ".ttl").toFile()
        val vectors = kotlin.io.path.createTempFile().toFile()
        source.deleteOnExit()
        vectors.deleteOnExit()
        source.writeText(
            """@prefix ex: <http://example.org/> .
            ex:A ex:r [ ex:r "hello"@en ] , 42 , "plain" .""",
        )
        val first = LoadRDF(source.path)
        val trained = TransE()
        trained.prepare(first.entities, first.relations, first.triples).run()
        trained.saveVectors(vectors.path)
        val second = LoadRDF(source.path)
        val loaded = TransE()
        loaded.loadVectors(vectors.path)
        validateRdfModel(loaded, second)
        assertEquals(first.entities.toSet(), second.entities.toSet())
        val expr = Exp("http://example.org/A", "http://example.org/r", "X", "X", "tail", 100.0)
        val extended = ExtendedModel(loaded, second.model, mutableListOf(expr))
        val graph = extended.model
        val objects = graph.listObjectsOfProperty(graph.createResource(expr.head), graph.createProperty(expr.relation)).toList()
        assertTrue(objects.any { it.isAnon })
        assertTrue(objects.any { it.isLiteral && it.asLiteral().language == "en" })
        assertTrue(objects.any { it.isLiteral && it.asLiteral().lexicalForm == "42" })
    }

    @Test
    fun legacyLiteralIdentifierRequiresRetraining() {
        val source = kotlin.io.path.createTempFile(suffix = ".ttl").toFile()
        val file = kotlin.io.path.createTempFile().toFile()
        source.deleteOnExit()
        file.deleteOnExit()
        source.writeText("""<http://example.org/A> <http://example.org/r> "hello" .""")
        val old = TransE()
        old.prepare(
            listOf("http://example.org/A", "hello"),
            listOf("http://example.org/r"),
            listOf(Triple("http://example.org/A", "hello", "http://example.org/r")),
        ).run()
        old.saveVectors(file.path)
        val restored = TransE()
        restored.loadVectors(file.path)
        org.junit.Assert.assertThrows(IllegalArgumentException::class.java) { validateRdfModel(restored, LoadRDF(source.path)) }
    }
}
