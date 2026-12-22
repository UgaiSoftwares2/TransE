package com.fujitsu.labs.transe

import org.junit.Assert

class TransRTest {
    @org.junit.Test
    fun test0() {
        val transE = TransR()
        val sampleData = makeSampleData()
        Assert.assertEquals(4, sampleData.first.size)
        Assert.assertEquals(2, sampleData.second.size)
        Assert.assertEquals(3, sampleData.third.size)
        transE.prepare(sampleData.first, sampleData.second, sampleData.third)
        transE.run()
        Assert.assertEquals(200, transE.entityVec[0].size)
        println(transE.entityVec[0].toList())
        Assert.assertEquals(3, transE.predictTail0("http://ex.com/A", "http://ex.com/r2").size)
        println(transE.predictTail0("http://ex.com/A", "http://ex.com/r2"))
        Assert.assertEquals(3, transE.predictTail("http://ex.com/A", "http://ex.com/r2", 0.8).size)
        println(transE.predictTail("http://ex.com/A", "http://ex.com/r1", -2.0))
    }

    @org.junit.Test
    fun test1() {
        val transE = TransR(ClassLoader.getSystemResource("params0.properties").path)
        val sampleData = makeSampleData()
        Assert.assertEquals(4, sampleData.first.size)
        Assert.assertEquals(2, sampleData.second.size)
        Assert.assertEquals(3, sampleData.third.size)
        transE.prepare(sampleData.first, sampleData.second, sampleData.third)
        transE.run()
        Assert.assertEquals(3, transE.predictTail0("http://ex.com/A", "http://ex.com/r2").size)
        println(transE.predictTail0("http://ex.com/A", "http://ex.com/r2"))
        Assert.assertEquals(3, transE.predictTail("http://ex.com/A", "http://ex.com/r2", 0.7).size)
        println(transE.predictTail("http://ex.com/A", "http://ex.com/r1", -2.0))
    }

    @org.junit.Test
    fun test11() {
        val file = ClassLoader.getSystemResource("graph.csv").path
        val csv = LoadCSV(file)
        val transE = TransR(ClassLoader.getSystemResource("params0.properties").path)
        transE.prepare(csv.entities, csv.relations, csv.triples)
        transE.run()
        val query = LoadQuery(ClassLoader.getSystemResource("query.csv").path)
        val exp = query.exps[0]

        val tail = transE.predictTail0(exp.head, exp.relation)
        val relation = transE.predictRelation0(exp.head, "http://ex.com/D")
        val head = transE.predictHead0(exp.relation, "http://ex.com/D")
        Assert.assertEquals(csv.entities.toSet() - exp.head - exp.relation, tail.keys)
        Assert.assertEquals(csv.relations.toSet(), relation.keys)
        Assert.assertEquals(csv.entities.toSet() - "http://ex.com/D" - exp.relation, head.keys)
        Assert.assertTrue((tail.values + relation.values + head.values).all { it.isFinite() })
        Assert.assertEquals(tail.filterValues { it < exp.score }, transE.predict(exp.head, exp.relation, exp.tail, exp.varLocation, exp.score))
        Assert.assertEquals(relation.filterValues { it < exp.score }, transE.predict(exp.head, exp.relation, "http://ex.com/D", "relation", exp.score))
        Assert.assertEquals(head.filterValues { it < exp.score }, transE.predict(exp.head, exp.relation, "http://ex.com/D", "head", exp.score))
    }

    @org.junit.Test
    fun test12() {
        val file = ClassLoader.getSystemResource("graph.csv").path
        val csv = LoadCSV(file)
        val transE = TransR(ClassLoader.getSystemResource("params1.properties").path)
        transE.prepare(csv.entities, csv.relations, csv.triples)
        transE.run()
        val query = LoadQuery(ClassLoader.getSystemResource("query.csv").path)
        val exp = query.exps[0]

        val tail = transE.predictTail0(exp.head, exp.relation)
        val relation = transE.predictRelation0(exp.head, "http://ex.com/D")
        val head = transE.predictHead0(exp.relation, "http://ex.com/D")
        Assert.assertEquals(csv.entities.toSet() - exp.head - exp.relation, tail.keys)
        Assert.assertEquals(csv.relations.toSet(), relation.keys)
        Assert.assertEquals(csv.entities.toSet() - "http://ex.com/D" - exp.relation, head.keys)
        Assert.assertTrue((tail.values + relation.values + head.values).all { it.isFinite() })
        Assert.assertEquals(tail.filterValues { it < exp.score }, transE.predict(exp.head, exp.relation, exp.tail, exp.varLocation, exp.score))
        Assert.assertEquals(relation.filterValues { it < exp.score }, transE.predict(exp.head, exp.relation, "http://ex.com/D", "relation", exp.score))
        Assert.assertEquals(head.filterValues { it < exp.score }, transE.predict(exp.head, exp.relation, "http://ex.com/D", "head", exp.score))
    }

    private fun makeSampleData(): Triple<List<String>, List<String>, List<Triple<String, String, String>>> {
        val entities = listOf("http://ex.com/A", "http://ex.com/B", "http://ex.com/C", "http://ex.com/D")
        val relations = listOf("http://ex.com/r1", "http://ex.com/r2")
        val triples =
            listOf(
                Triple("http://ex.com/A", "http://ex.com/B", "http://ex.com/r1"),
                Triple("http://ex.com/A", "http://ex.com/C", "http://ex.com/r1"),
                Triple("http://ex.com/A", "http://ex.com/D", "http://ex.com/r2"),
            )
        return Triple(entities, relations, triples)
    }
}
