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
        Assert.assertEquals(4, transE.predictTail0("http://ex.com/A", "http://ex.com/r2").size)
        println(transE.predictTail0("http://ex.com/A", "http://ex.com/r2"))
        Assert.assertEquals(4, transE.predictTail("http://ex.com/A", "http://ex.com/r2", 0.8).size)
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
        Assert.assertEquals(4, transE.predictTail0("http://ex.com/A", "http://ex.com/r2").size)
        println(transE.predictTail0("http://ex.com/A", "http://ex.com/r2"))
        Assert.assertEquals(4, transE.predictTail("http://ex.com/A", "http://ex.com/r2", 0.7).size)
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

        // TAIL の予測
        var predict = transE.predict(exp.head, exp.relation, exp.tail, exp.varLocation, exp.score)
        Assert.assertEquals(6, predict.size)
        println(predict)
//        Assert.assertEquals("http://ex.com/C", predict.toList()[0].first)

        // RELATIONの予測
        predict = transE.predict(exp.head, exp.relation, "http://ex.com/D", "relation", exp.score)
        Assert.assertEquals(3, predict.size)
        Assert.assertEquals("http://ex.com/r2", predict.toList()[0].first)
        // HEADの予測
        predict = transE.predict(exp.head, exp.relation, "http://ex.com/D", "head", exp.score)
        Assert.assertEquals(6, predict.size)
        Assert.assertEquals("http://ex.com/C", predict.toList()[0].first)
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

        // TAIL の予測
        var predict = transE.predict(exp.head, exp.relation, exp.tail, exp.varLocation, exp.score)
        Assert.assertEquals(transE.predictTail0(exp.head, exp.relation).filterValues { it < exp.score }, predict)
        println(predict)
//        Assert.assertEquals("http://ex.com/C", predict.toList()[0].first)

        // RELATIONの予測
        predict = transE.predict(exp.head, exp.relation, "http://ex.com/D", "relation", exp.score)
        Assert.assertEquals(transE.predictRelation0(exp.head, "http://ex.com/D").filterValues { it < exp.score }, predict)
        Assert.assertEquals("http://ex.com/r2", predict.toList()[0].first)
        // HEADの予測
        predict = transE.predict(exp.head, exp.relation, "http://ex.com/D", "head", exp.score)
        Assert.assertEquals(transE.predictHead0(exp.relation, "http://ex.com/D").filterValues { it < exp.score }, predict)
        Assert.assertEquals("http://ex.com/C", predict.toList()[0].first)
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
