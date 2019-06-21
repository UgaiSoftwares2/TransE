package com.fujitsu.labs.transe

import org.junit.Assert

class EvaluaterTest {

    val file = "SpeckledBand.ttl"
    val csv = LoadRDF(file, "TURTLE")

    @org.junit.Test
    fun test02() {
        val transE = TransU(ClassLoader.getSystemResource("params0.properties").path)
        val entities = listOf("A", "B", "C", "D")
        Assert.assertEquals(4, entities.size)
        val relations = listOf("r1", "r2")
        Assert.assertEquals(2, relations.size)
        val triples = listOf(Triple("A", "B", "r1"), Triple("A", "C", "r1"), Triple("A", "D", "r2"))
        Assert.assertEquals(3, triples.size)
        transE.prepare(entities, relations, triples).run()
        val predict = transE.predictTail0("A", "r2")
        println("transE.predictTail0(\"A\", \"r2\") : ${predict}")
        Assert.assertEquals(4, predict.size)
        val evaluater = Evaluater()
        println(evaluater.evalTail(triples, transE))
    }

    @org.junit.Test
    fun test03() {
        val transE = TransE(ClassLoader.getSystemResource("params0.properties").path)
        val entities = listOf("A", "B", "C", "D")
        Assert.assertEquals(4, entities.size)
        val relations = listOf("r1", "r2")
        Assert.assertEquals(2, relations.size)
        val triples = listOf(Triple("A", "B", "r1"), Triple("A", "C", "r1"), Triple("A", "D", "r2"))
        Assert.assertEquals(3, triples.size)
        transE.prepare(entities, relations, triples).run()
        val predict = transE.predictTail0("A", "r2")
        println("transE.predictTail0(\"A\", \"r2\") : ${predict}")
        Assert.assertEquals(3, predict.size)
        val evaluater = Evaluater()
        println(evaluater.evalTail(triples, transE))
    }

    @org.junit.Test
    fun test04() {
        val transE = TransR(ClassLoader.getSystemResource("params0.properties").path)
        val entities = listOf("A", "B", "C", "D")
        Assert.assertEquals(4, entities.size)
        val relations = listOf("r1", "r2")
        Assert.assertEquals(2, relations.size)
        val triples = listOf(Triple("A", "B", "r1"), Triple("A", "C", "r1"), Triple("A", "D", "r2"))
        Assert.assertEquals(3, triples.size)
        transE.prepare(entities, relations, triples).run()
        val predict = transE.predictTail0("A", "r2")
        println("transE.predictTail0(\"A\", \"r2\") : ${predict}")
        Assert.assertEquals(3, predict.size)
        val evaluater = Evaluater()
        println(evaluater.evalTail(triples, transE))
    }

    @org.junit.Test
    fun testTransRTail() {
        val transE = TransR(ClassLoader.getSystemResource("params0.properties").path)
        transE.prepare(csv.entities, csv.relations, csv.triples)
        transE.run()
        val evaluater = Evaluater()
        println(evaluater.evalTail(csv.triples, transE))
    }

    @org.junit.Test
    fun testTransUTail() {
        val transE = TransU()
        transE.prepare(csv.entities, csv.relations, csv.triples)
        transE.run()
        val evaluater = Evaluater()
        println(evaluater.evalTail(csv.triples, transE))
    }

    @org.junit.Test
    fun testTransURelation() {
        val transE = TransU()
        transE.prepare(csv.entities, csv.relations, csv.triples)
        transE.run()
        val evaluater = Evaluater()
        println(evaluater.evalRelation(csv.triples, transE))
    }

    @org.junit.Test
    fun testTransETail() {
        val transE = TransE()
        transE.prepare(csv.entities, csv.relations, csv.triples)
        transE.run()
        val evaluater = Evaluater()
        println(evaluater.evalTail(csv.triples, transE))
    }

    @org.junit.Test
    fun testTransERelation() {
        val transE = TransE()
        transE.prepare(csv.entities, csv.relations, csv.triples)
        transE.run()
        val evaluater = Evaluater()
        println(evaluater.evalRelation(csv.triples, transE))
    }
}