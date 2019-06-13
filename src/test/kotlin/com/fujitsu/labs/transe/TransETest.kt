package com.fujitsu.labs.transe

import org.junit.Assert.assertEquals
import org.apache.jena.query.QueryExecutionFactory
import org.apache.jena.query.QueryFactory
import org.apache.jena.query.ResultSetFormatter

class TransETest {

    @org.junit.Test
    fun he2() {
        val transE = TransE()
        val entities = listOf("A", "B", "C", "D")
        assertEquals(4, entities.size)
        val relations = listOf("r1", "r2")
        assertEquals(2, relations.size)
        val triples = listOf(Triple("A", "B", "r1"), Triple("A", "C", "r1"), Triple("A", "D", "r2"))
        assertEquals(3, triples.size)
        transE.prepare(entities, relations, triples).run()
        assertEquals(4, transE.predictTail0("A", "r2").size)
        println(transE.predictTail0("A", "r2"))
//        assertEquals(1, transE.predictTail("A", "r2", 0.7).size)
        println(transE.predictTail("A", "r1", -2.0))
    }

    @org.junit.Test
    fun test1() {
        val file = ClassLoader.getSystemResource("graph.csv").path
        println(file)
        val csv = LoadCSV(file)
        val transE = TransE()
        val entities = csv.entities
        val relations = csv.relations
        val triples = csv.triples
        transE.prepare(entities, relations, triples)
        transE.run()
        val query = LoadQuery(ClassLoader.getSystemResource("query.csv").path)
        val exp = query.exps[0]
        println(exp)
        println(transE.predict(exp.head, exp.relation, exp.tail, exp.varLocation, exp.score))
        println(transE.predict(exp.head, exp.relation, "D", "relation", exp.score))
        println(transE.predict(exp.head, exp.relation, "D", "head", exp.score))
    }

    @org.junit.Test
    fun test2() {
        val csv = LoadCSV(ClassLoader.getSystemResource("graph.csv").path)
        val transE = TransE()
        val entities = csv.entities
        val relations = csv.relations
        val triples = csv.triples
        val queryObject = LoadQuery(ClassLoader.getSystemResource("query.csv").path)
        transE.prepare(entities, relations, triples)
        transE.run()
        val exps = queryObject.exps
        val model = csv.model
        val extendedModel = ExtendedModel(transE, model, exps)
        model.write(System.out, "TURTLE")

        println(queryObject.getQueryString())
        val query = QueryFactory.create(queryObject.getQueryString())

        val qexec = QueryExecutionFactory.create(query, extendedModel.model)
        val resultSet = qexec.execSelect()
        ResultSetFormatter.out(System.out, resultSet, query)
        exps.forEach { exp ->
            print("Score of " + exp.valName + " = ")
            println(extendedModel.predictMap[exp.valName])
        }
    }
}
