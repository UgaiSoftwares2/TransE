package com.fujitsu.labs.transe

import org.apache.jena.query.QueryExecutionFactory
import org.apache.jena.query.QueryFactory
import org.assertj.core.api.Assertions.assertThat
import org.junit.Assert
import java.io.StringWriter

class ExtendedModelTest {
    @org.junit.Test
    fun test2() {
        val csv = LoadCSV(ClassLoader.getSystemResource("graph.csv").path)
        val queryObject = LoadQuery(ClassLoader.getSystemResource("query3.csv").path)
        val transE = TransE(ClassLoader.getSystemResource("params0.properties").path)
        transE.prepare(csv.entities, csv.relations, csv.triples)
        transE.run()
        val extendedModel = ExtendedModel(transE, csv.model, queryObject.exps)
        val sw = StringWriter()
        extendedModel.model.write(sw, "TURTLE")
        extendedModel.model.write(System.out, "TURTLE")
        Assert.assertTrue(sw.toString().startsWith("<http://ex.com/C>"))
        sw.close()
        println(extendedModel.predictMap)
        assertThat(
            extendedModel.predictMap
                .get("RELATION")!!
                .toList()[0]
                .first,
        ).isEqualTo("http://ex.com/r2")
//        assertThat(extendedModel.predictMap.get("HEAD")!!.toList()[0].first).isEqualTo("http://ex.com/A")
//        assertThat(extendedModel.predictMap.get("TAIL")!!.toList()[0].first).isEqualTo("http://ex.com/A")
    }

    @org.junit.Test
    fun test4() {
        val csv = LoadCSV(ClassLoader.getSystemResource("graph.csv").path)
        val queryObject = LoadQuery(ClassLoader.getSystemResource("query.csv").path)
        val transE = TransE(ClassLoader.getSystemResource("params0.properties").path)
        transE.prepare(csv.entities, csv.relations, csv.triples)
        transE.run()
        val extendedModel = ExtendedModel(transE, csv.model, queryObject.exps)
        val query = QueryFactory.create(queryObject.getQueryString())

        val qexec = QueryExecutionFactory.create(query, extendedModel.model)
        val resultSet = qexec.execSelect()
        var qs = resultSet.next()
        assertThat(qs.get("TAIL").toString()).isEqualTo("http://aaa.com/B")
        assertThat(qs.get("D").toString()).isEqualTo("http://aaa.com/D")
        qs = resultSet.next()
        assertThat(qs.get("TAIL").toString()).isEqualTo("http://ex.com/B")
        assertThat(qs.get("D").toString()).isEqualTo("http://ex.com/D")
    }
}
