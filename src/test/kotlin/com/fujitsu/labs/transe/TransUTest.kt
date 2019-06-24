package com.fujitsu.labs.transe

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals

class TransUTest {

    @org.junit.Test
    fun test0() {
        val transE = TransU()
        val entities = listOf("A", "B", "C", "D")
        assertEquals(4, entities.size)
        val relations = listOf("r1", "r2")
        assertEquals(2, relations.size)
        val triples = listOf(Triple("A", "B", "r1"), Triple("A", "C", "r1"), Triple("A", "D", "r2"))
        assertEquals(3, triples.size)
        transE.prepare(entities, relations, triples).run()
        val predict = transE.predictTail0("A", "r2")
        println("transE.predictTail0(\"A\", \"r2\") : ${predict}")
        assertEquals(4, predict.size)
        assertEquals(4, transE.predictTail("A", "r2", 0.6).size)
        assertEquals(0, transE.predictTail("A", "r1", -2.0).size)
    }

    @org.junit.Test
    fun test01() {
        val transE = TransU(ClassLoader.getSystemResource("params0.properties").path)
        val entities = listOf("A", "B", "C", "D")
        assertEquals(4, entities.size)
        val relations = listOf("r1", "r2")
        assertEquals(2, relations.size)
        val triples = listOf(Triple("A", "B", "r1"), Triple("A", "C", "r1"), Triple("A", "D", "r2"))
        assertEquals(3, triples.size)
        transE.prepare(entities, relations, triples).run()
        val predict = transE.predictTail0("A", "r2")
        println("transE.predictTail0(\"A\", \"r2\") : ${predict}")
        assertEquals(4, predict.size)
//        assertEquals("D", predict.toList()[0].first)
        assertEquals(4, transE.predictTail("A", "r2", 0.6).size)
        assertEquals(0, transE.predictTail("A", "r1", -2.0).size)
        val pp = predict["B"]
        println(predict.toList().indexOf(Pair("B", pp)))
    }

    @org.junit.Test
    fun test02() {
        val transE = TransU(ClassLoader.getSystemResource("params0.properties").path)
        val entities = listOf("A", "B", "C", "D")
        assertEquals(4, entities.size)
        val relations = listOf("r1", "r2")
        assertEquals(2, relations.size)
        val triples = listOf(Triple("A", "B", "r1"), Triple("A", "C", "r1"), Triple("A", "D", "r2"))
        assertEquals(3, triples.size)
        transE.prepare(entities, relations, triples).run()
        val predict = transE.predictTail0("A", "r2")
        println("transE.predictTail0(\"A\", \"r2\") : ${predict}")
        assertEquals(4, predict.size)
    }

    @org.junit.Test
    fun test1() {
        val file = ClassLoader.getSystemResource("graph.csv").path
        val csv = LoadCSV(file)
        val transE = TransU()
        transE.prepare(csv.entities, csv.relations, csv.triples)
        transE.run()
        val query = LoadQuery(ClassLoader.getSystemResource("query.csv").path)
        val exp = query.exps[0]
        /**
         * TAIL の予測
         */
        var predict = transE.predict(exp.head, exp.relation, exp.tail, exp.varLocation, exp.score)
        assertEquals(7, predict.size)
//        assertEquals("http://ex.com/r2", predict.toList()[0].first)
        /**
         * RELATIONの予測
         */
        predict = transE.predict(exp.head, exp.relation, "http://ex.com/D", "relation", exp.score)
        assertEquals(3, predict.size)
        predict = transE.predict(exp.head, exp.relation, "http://ex.com/D", "head", exp.score)
        assertEquals(7, predict.size)
    }

    @org.junit.Test
    fun test11() {
        val file = ClassLoader.getSystemResource("graph.csv").path
        val csv = LoadCSV(file)
        val transE = TransU(ClassLoader.getSystemResource("params0.properties").path)
        transE.prepare(csv.entities, csv.relations, csv.triples)
        transE.run()
        val query = LoadQuery(ClassLoader.getSystemResource("query.csv").path)
        val exp = query.exps[0]
        /**
         * TAIL の予測
         */
        var predict = transE.predict(exp.head, exp.relation, exp.tail, exp.varLocation, exp.score)
        assertEquals(7, predict.size)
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
        assertEquals(7, predict.size)
        assertEquals("http://ex.com/C", predict.toList()[0].first)
    }

    @org.junit.Test
    fun testppp() {
        runBlocking {
            val channel = Channel<Int>(2)
            val job = launch(Dispatchers.Default) {
                //Jobの返り値をもらう
                repeat(5) {
                    println(channel.receive())
                    delay(200) //200msの待ちをいれる
                }
            }
            launch(Dispatchers.Default) {
                for (x in 1..5) channel.send(x * x)
            }
//            job.join() //receive()が終わるまで待つ（中断）
        }
        println("Done!")
    }

    /**
     * l1Flag = false
     * method = 1
     */
    @org.junit.Test
    fun test12() {
        val file = ClassLoader.getSystemResource("graph.csv").path
        val csv = LoadCSV(file)
        val transE = TransU(ClassLoader.getSystemResource("params1.properties").path)
        transE.prepare(csv.entities, csv.relations, csv.triples)
        transE.run()
        val query = LoadQuery(ClassLoader.getSystemResource("query.csv").path)
        val exp = query.exps[0]
        /**
         * TAIL の予測
         */
        var predict = transE.predict(exp.head, exp.relation, exp.tail, exp.varLocation, exp.score)
        assertEquals(5, predict.size)
//        assertEquals("http://ex.com/D", predict.toList()[0].first)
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
        assertEquals(5, predict.size)
//        assertEquals("http://ex.com/C", predict.toList()[0].first)
    }
}
