package com.fujitsu.labs.transe

import org.apache.jena.query.QueryExecutionFactory
import org.apache.jena.query.QueryFactory
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class CsvIdentifierIntegrationTest {
    @Test
    fun csvAndQueryUseSameIdentifiers() {
        for (separator in listOf(',', '\t')) {
            val file = kotlin.io.path.createTempFile().toFile()
            file.deleteOnExit()
            file.writeText(listOf("A", "r", "http://example.org/B").joinToString(separator.toString()))
            val csv = LoadCSV(file.path, separator)
            assertEquals(listOf("http://ex.com/A", "http://example.org/B"), csv.entities)
            assertEquals(listOf("http://ex.com/r"), csv.relations)
            val model = TransE()
            model.prepare(csv.entities, csv.relations, csv.triples).run()
            val query = LoadQuery(listOf(Triple("A", "r", "??X(100.0)")))
            val extended = ExtendedModel(model, csv.model, query.exps)
            assertEquals(setOf("http://ex.com/A", "http://example.org/B"), extended.predictMap.getValue("X").keys)
            QueryExecutionFactory.create(QueryFactory.create(query.getQueryString()), extended.model).use {
                assertTrue(it.execSelect().hasNext())
            }
        }
    }

    @Test
    fun oldCsvModelRequiresRetraining() {
        val file = kotlin.io.path.createTempFile().toFile()
        val vectors = kotlin.io.path.createTempFile().toFile()
        file.deleteOnExit()
        vectors.deleteOnExit()
        file.writeText("A,r,B")
        val old = TransE()
        old.prepare(listOf("A", "B"), listOf("r"), listOf(Triple("A", "B", "r"))).run()
        old.saveVectors(vectors.path)
        val restored = TransE()
        restored.loadVectors(vectors.path)
        org.junit.Assert.assertThrows(IllegalArgumentException::class.java) { validateCsvModel(restored, LoadCSV(file.path)) }
    }

    @Test
    fun invalidIdentifierIsRejected() {
        val file = kotlin.io.path.createTempFile().toFile()
        file.deleteOnExit()
        file.writeText("A B,r,C")
        org.junit.Assert.assertThrows(IllegalArgumentException::class.java) { LoadCSV(file.path) }
        org.junit.Assert.assertThrows(IllegalArgumentException::class.java) { LoadQuery(listOf(Triple("A B", "r", "??X"))) }
    }
}
