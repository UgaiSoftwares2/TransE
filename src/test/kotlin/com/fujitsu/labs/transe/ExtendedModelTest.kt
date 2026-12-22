package com.fujitsu.labs.transe

import org.apache.jena.query.QueryExecutionFactory
import org.apache.jena.query.QueryFactory
import org.assertj.core.api.Assertions.assertThat
import org.junit.Assert
import org.nd4j.linalg.factory.Nd4j

class ExtendedModelTest {
    @org.junit.Test
    fun test2() {
        val csv = LoadCSV(ClassLoader.getSystemResource("graph.csv").path)
        val queryObject = LoadQuery(ClassLoader.getSystemResource("query3.csv").path)
        val transE =
            TransE().apply {
                entityNdMap0 = csv.entities.associateWith { Nd4j.create(doubleArrayOf(0.0)) }
                relationNdMap0 =
                    csv.relations.associateWith { name ->
                        Nd4j.create(doubleArrayOf(if (name == "http://ex.com/r2") 0.0 else 2.0))
                    }
            }
        val extendedModel = ExtendedModel(transE, csv.model, queryObject.exps)
        Assert.assertTrue(extendedModel.model.containsAll(csv.model))
        println(extendedModel.predictMap)
        assertThat(extendedModel.predictMap.get("RELATION")!!.toList()[0].first).isEqualTo("http://ex.com/r2")
//        assertThat(extendedModel.predictMap.get("HEAD")!!.toList()[0].first).isEqualTo("http://ex.com/A")
//        assertThat(extendedModel.predictMap.get("TAIL")!!.toList()[0].first).isEqualTo("http://ex.com/A")
    }

    @org.junit.Test
    fun test4() {
        val csv = LoadCSV(ClassLoader.getSystemResource("graph.csv").path)
        val queryObject = LoadQuery(ClassLoader.getSystemResource("query.csv").path)
        val transE =
            TransE().apply {
                entityNdMap0 = csv.entities.associateWith { Nd4j.create(doubleArrayOf(0.0)) }
                relationNdMap0 =
                    csv.relations.associateWith { name ->
                        Nd4j.create(doubleArrayOf(if (name == "http://ex.com/r2") 0.0 else 2.0))
                    }
            }
        val extendedModel = ExtendedModel(transE, csv.model, queryObject.exps)
        val query = QueryFactory.create(queryObject.getQueryString())

        val qexec = QueryExecutionFactory.create(query, extendedModel.model)
        val resultSet = qexec.execSelect()
        val bindings = mutableListOf<Pair<String, String>>()
        while (resultSet.hasNext()) {
            val row = resultSet.next()
            bindings.add(row.get("TAIL").toString() to row.get("D").toString())
        }
        assertThat(bindings).containsExactlyInAnyOrder(
            "http://aaa.com/B" to "http://aaa.com/D",
            "http://ex.com/B" to "http://ex.com/D",
        )
    }
}
