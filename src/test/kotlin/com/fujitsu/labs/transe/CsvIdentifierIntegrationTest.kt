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
}
