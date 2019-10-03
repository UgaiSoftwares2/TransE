package com.fujitsu.labs.transe

import org.junit.Assert.assertEquals

class TransE2Test {

    @org.junit.Test
    fun test0() {
        val transE = TransE2()
        val entities = listOf("A", "B", "C", "D")
        assertEquals(4, entities.size)
        val relations = listOf("r1", "r2")
        assertEquals(2, relations.size)
        val triples = listOf(Triple("A", "B", "r1"), Triple("A", "C", "r1"), Triple("A", "D", "r2"))
        assertEquals(3, triples.size)
        transE.prepare(entities, relations, triples).run()
        val predict = transE.predictTail0("A", "r2")
        println("transE.predictTail0(\"A\", \"r2\") : ${predict}")
        assertEquals(3, predict.size)
        assertEquals(3, transE.predictTail("A", "r2", -1.0).size)
        assertEquals(3, transE.predictTail("A", "r1", -1.0).size)
    }

    @org.junit.Test
    fun test01() {
        val transE = TransE2(ClassLoader.getSystemResource("params0.properties").path)
        val entities = listOf("A", "B", "C", "D")
        assertEquals(4, entities.size)
        val relations = listOf("r1", "r2")
        assertEquals(2, relations.size)
        val triples = listOf(Triple("A", "B", "r1"), Triple("A", "C", "r1"), Triple("A", "D", "r2"))
        assertEquals(3, triples.size)
        transE.prepare(entities, relations, triples).run()
        val predict = transE.predictTail0("A", "r2")
        println("transE.predictTail0(\"A\", \"r2\") : ${predict}")
        assertEquals(3, predict.size)
        assertEquals("D", predict.toList()[0].first)
        println(transE.predictTail("A", "r2", 0.1))
        assertEquals(3, transE.predictTail("A", "r2", -1.0).size)
        println(transE.predictTail("A", "r1", 0.0))
        assertEquals(3, transE.predictTail("A", "r1", 0.0).size)
    }

    @org.junit.Test
    fun test1() {
        val file = ClassLoader.getSystemResource("graph.csv").path
        val csv = LoadCSV(file)
        val transE = TransE2()
        transE.prepare(csv.entities, csv.relations, csv.triples)
        transE.run()
        val query = LoadQuery(ClassLoader.getSystemResource("query2.csv").path)
        val exp = query.exps[0]
        /**
         * TAIL の予測
         */
        var predict = transE.predict(exp.head, exp.relation, exp.tail, exp.varLocation, -1.0)
        println(predict)
        assertEquals(5, predict.size)
//        assertEquals("http://ex.com/C", predict.toList()[0].first)
        /**
         * RELATIONの予測
         */
        predict = transE.predict(exp.head, exp.relation, "http://ex.com/D", "relation", exp.score)
        assertEquals(3, predict.size)
        predict = transE.predict(exp.head, exp.relation, "http://ex.com/D", "head", -1.0)
        assertEquals(5, predict.size)
    }

    @org.junit.Test
    fun test11() {
        val file = ClassLoader.getSystemResource("graph.csv").path
        val csv = LoadCSV(file)
        val transE: Embedding = TransE2(ClassLoader.getSystemResource("params0.properties").path)
        transE.prepare(csv.entities, csv.relations, csv.triples)
        transE.run()
        val query = LoadQuery(ClassLoader.getSystemResource("query2.csv").path)
        val exp = query.exps[0]
        /**
         * TAIL の予測
         */
        var predict = transE.predict(exp.head, exp.relation, exp.tail, exp.varLocation, exp.score)
        assertEquals(2, predict.size)
        println(predict)
//        assertEquals("http://ex.com/C", predict.toList()[0].first)
        /**
         * RELATIONの予測
         */
        predict = transE.predict(exp.head, exp.relation, "http://ex.com/D", "relation", exp.score)
        assertEquals(3, predict.size)
//        assertEquals("http://ex.com/r2", predict.toList()[0].first)
        /**
         * HEADの予測
         */
        predict = transE.predict(exp.head, exp.relation, "http://ex.com/D", "head", exp.score)
        assertEquals(1, predict.size)
        assertEquals("http://ex.com/C", predict.toList()[0].first)
    }

    /**
     * l1Flag = false
     * method = 1
     */
    @org.junit.Test
    fun test12() {
        val file = ClassLoader.getSystemResource("graph.csv").path
        val csv = LoadCSV(file)
        val transE = TransE2(ClassLoader.getSystemResource("params1.properties").path)
        transE.prepare(csv.entities, csv.relations, csv.triples)
        transE.run()
        val query = LoadQuery(ClassLoader.getSystemResource("query2.csv").path)
        val exp = query.exps[0]
        /**
         * TAIL の予測
         */
        var predict = transE.predict(exp.head, exp.relation, exp.tail, exp.varLocation, exp.score)
        println(predict)
        assertEquals(3, predict.size)
//        assertEquals("http://ex.com/D", predict.toList()[0].first)
        /**
         * RELATIONの予測
         */
        predict = transE.predict(exp.head, exp.relation, "http://ex.com/D", "relation", exp.score)
        assertEquals(3, predict.size)
        assertEquals("http://ex.com/r2", predict.toList()[0].first)
        /**
         * HEADの予測
         */
        predict = transE.predict(exp.head, exp.relation, "http://ex.com/D", "head", exp.score)
        assertEquals(1, predict.size)
        assertEquals("http://ex.com/C", predict.toList()[0].first)
    }
}
