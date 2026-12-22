package com.fujitsu.labs.transe

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import smile.clustering.HierarchicalClustering
import smile.clustering.KMeans
import smile.clustering.linkage.UPGMALinkage
import smile.math.distance.EuclideanDistance
import java.io.File

class TransETest {
    @org.junit.Test
    fun test0() {
        val transE = TransE()
        val entities = listOf("A", "B", "C", "D")
        assertEquals(4, entities.size)
        val relations = listOf("r1", "r2")
        assertEquals(2, relations.size)
        val triples = listOf(Triple("A", "B", "r1"), Triple("A", "C", "r1"), Triple("A", "D", "r2"))
        assertEquals(3, triples.size)
        transE.prepare(entities, relations, triples).run()
        val predict = transE.predictTail0("A", "r2")
        println("transE.predictTail0(\"A\", \"r2\") : $predict")
        assertEquals(4, predict.size)
        assertTrue(predict.values.all { it.isFinite() })
        assertEquals(predict.filterValues { it < 0.1 }, transE.predictTail("A", "r2", 0.1))
        assertEquals(transE.predictTail0("A", "r1").filterValues { it < 2.0 }, transE.predictTail("A", "r1", 2.0))
    }

    @org.junit.Test
    fun test01() {
        val transE = TransE(ClassLoader.getSystemResource("params0.properties").path)
        val entities = listOf("A", "B", "C", "D")
        assertEquals(4, entities.size)
        val relations = listOf("r1", "r2")
        assertEquals(2, relations.size)
        val triples = listOf(Triple("A", "B", "r1"), Triple("A", "C", "r1"), Triple("A", "D", "r2"))
        assertEquals(3, triples.size)
        transE.prepare(entities, relations, triples).run()
        val predict = transE.predictTail0("A", "r2")
        println("transE.predictTail0(\"A\", \"r2\") : $predict")
        assertEquals(4, predict.size)
        assertEquals("D", predict.toList()[0].first)
        assertTrue(predict.values.all { it.isFinite() })
        assertEquals(predict.filterValues { it < 0.1 }, transE.predictTail("A", "r2", 0.1))
        assertEquals(transE.predictTail0("A", "r1").filterValues { it < 2.0 }, transE.predictTail("A", "r1", 2.0))
    }

    @org.junit.Test
    fun test001() {
        val transE = TransE(ClassLoader.getSystemResource("params0.properties").path)
        val entities = listOf("A", "B", "C", "D", "E", "F", "T")
        val relations = listOf("r1", "r2", "r3")
        val triples =
            listOf(
                Triple("A", "B", "r2"),
                Triple("A", "C", "r2"),
                Triple("C", "T", "r3"),
                Triple("A", "D", "r2"),
                Triple("D", "T", "r3"),
                Triple("A", "E", "r2"),
                Triple("E", "T", "r3"),
                Triple("A", "F", "r1"),
                Triple("F", "T", "r3"),
            )
        transE.prepare(entities, relations, triples).run()
        val predict = transE.predictTail0("B", "r3")
        println("transE.predictTail0(\"A\", \"r2\") : $predict")
    }

    @org.junit.Test
    fun testConstructKG() {
        val transE = TransE(ClassLoader.getSystemResource("params0.properties").path)
        val entities = listOf("A", "B", "C", "D")
        assertEquals(4, entities.size)
        val relations = listOf("r1", "r2")
        assertEquals(2, relations.size)
        val triples = listOf(Triple("A", "B", "r1"), Triple("A", "C", "r1"), Triple("A", "D", "r2"))
        assertEquals(3, triples.size)
        transE.prepare(entities, relations, triples)
        transE.entityVec = arrayOf(doubleArrayOf(0.0), doubleArrayOf(1.0), doubleArrayOf(1.0), doubleArrayOf(3.0))
        transE.relationVec = arrayOf(doubleArrayOf(1.0), doubleArrayOf(3.0))
        val graph = transE.constructKG(0.1)
        assertEquals(3, graph.size)
        assertEquals(setOf(Triple("A", "r1", "B"), Triple("A", "r1", "C"), Triple("A", "r2", "D")), graph.toSet())
    }

    @org.junit.Test
    fun testConstructKG2() {
        val file = ClassLoader.getSystemResource("graph.csv").path
        val csv = LoadCSV(file)
        val transE = TransE(ClassLoader.getSystemResource("params0.properties").path)
        transE.prepare(csv.entities, csv.relations, csv.triples)
        transE.run()
        val graph = transE.constructKG(10.0)
        assertEquals(108, graph.size)
//        assertEquals(Triple("http://ex.com/A", "http://ex.com/r1", "http://ex.com/A"), graph[0])
    }

    @org.junit.Test
    fun testSaveVectors() {
        val transE = TransE(ClassLoader.getSystemResource("params0.properties").path)
        val entities = listOf("A", "B", "C", "D")
        assertEquals(4, entities.size)
        val relations = listOf("r1", "r2")
        assertEquals(2, relations.size)
        val triples = listOf(Triple("A", "B", "r1"), Triple("A", "C", "r1"), Triple("A", "D", "r2"))
        assertEquals(3, triples.size)
        transE.prepare(entities, relations, triples).run()
        val fileName = "TestModel.bin"
        val file = File(fileName)
        if (file.exists()) file.delete()
        transE.saveVectors(fileName)
        val newTransE = TransE(ClassLoader.getSystemResource("params0.properties").path)
        newTransE.loadVectors(fileName)
        file.delete()
        val predict = newTransE.predictTail0("A", "r2")
        println("transE.predictTail0(\"A\", \"r2\") : $predict")
        assertEquals(entities.toSet(), predict.keys)
        assertTrue(predict.values.all { it.isFinite() })
        assertEquals(transE.predictTail0("A", "r2"), predict)
        assertEquals(transE.predictHead0("r2", "D"), newTransE.predictHead0("r2", "D"))
        assertEquals(transE.predictRelation0("A", "D"), newTransE.predictRelation0("A", "D"))
    }

    @org.junit.Test
    fun test1() {
        val file = ClassLoader.getSystemResource("graph.csv").path
        val csv = LoadCSV(file)
        val transE = TransE()
        transE.prepare(csv.entities, csv.relations, csv.triples)
        transE.run()
        val query = LoadQuery(ClassLoader.getSystemResource("query.csv").path)
        val exp = query.exps[0]

        val tail = transE.predictTail0(exp.head, exp.relation)
        val relation = transE.predictRelation0(exp.head, "http://ex.com/D")
        val head = transE.predictHead0(exp.relation, "http://ex.com/D")
        assertEquals(csv.entities.toSet(), tail.keys)
        assertEquals(csv.relations.toSet(), relation.keys)
        assertEquals(csv.entities.toSet(), head.keys)
        assertTrue((tail.values + relation.values + head.values).all { it.isFinite() })
        assertEquals(tail.filterValues { it < exp.score }, transE.predict(exp.head, exp.relation, exp.tail, exp.varLocation, exp.score))
        assertEquals(relation.filterValues { it < exp.score }, transE.predict(exp.head, exp.relation, "http://ex.com/D", "relation", exp.score))
        assertEquals(head.filterValues { it < exp.score }, transE.predict(exp.head, exp.relation, "http://ex.com/D", "head", exp.score))
    }

    @org.junit.Test
    fun test11() {
        val file = ClassLoader.getSystemResource("graph.csv").path
        val csv = LoadCSV(file)
        val transE: Embedding = TransE(ClassLoader.getSystemResource("params0.properties").path)
        transE.prepare(csv.entities, csv.relations, csv.triples)
        transE.run()
        val query = LoadQuery(ClassLoader.getSystemResource("query.csv").path)
        val exp = query.exps[0]

        val tail = transE.predictTail0(exp.head, exp.relation)
        val relation = transE.predictRelation0(exp.head, "http://ex.com/D")
        val head = transE.predictHead0(exp.relation, "http://ex.com/D")
        assertEquals(csv.entities.toSet(), tail.keys)
        assertEquals(csv.relations.toSet(), relation.keys)
        assertEquals(csv.entities.toSet(), head.keys)
        assertTrue((tail.values + relation.values + head.values).all { it.isFinite() })
        assertEquals(tail.filterValues { it < exp.score }, transE.predict(exp.head, exp.relation, exp.tail, exp.varLocation, exp.score))
        assertEquals(relation.filterValues { it < exp.score }, transE.predict(exp.head, exp.relation, "http://ex.com/D", "relation", exp.score))
        assertEquals(head.filterValues { it < exp.score }, transE.predict(exp.head, exp.relation, "http://ex.com/D", "head", exp.score))
    }

    /**
     * l1Flag = false
     * method = 1
     */
    @org.junit.Test
    fun test12() {
        val file = ClassLoader.getSystemResource("graph.csv").path
        val csv = LoadCSV(file)
        val transE = TransE(ClassLoader.getSystemResource("params1.properties").path)
        transE.prepare(csv.entities, csv.relations, csv.triples)
        transE.run()
        val query = LoadQuery(ClassLoader.getSystemResource("query.csv").path)
        val exp = query.exps[0]

        val tail = transE.predictTail0(exp.head, exp.relation)
        val relation = transE.predictRelation0(exp.head, "http://ex.com/D")
        val head = transE.predictHead0(exp.relation, "http://ex.com/D")
        assertEquals(csv.entities.toSet(), tail.keys)
        assertEquals(csv.relations.toSet(), relation.keys)
        assertEquals(csv.entities.toSet(), head.keys)
        assertTrue((tail.values + relation.values + head.values).all { it.isFinite() })
        assertEquals(tail.filterValues { it < exp.score }, transE.predict(exp.head, exp.relation, exp.tail, exp.varLocation, exp.score))
        assertEquals(relation.filterValues { it < exp.score }, transE.predict(exp.head, exp.relation, "http://ex.com/D", "relation", exp.score))
        assertEquals(head.filterValues { it < exp.score }, transE.predict(exp.head, exp.relation, "http://ex.com/D", "head", exp.score))
    }

    @org.junit.Test
    fun clusterTest0() {
        val file = ClassLoader.getSystemResource("graph.csv").path
        val csv = LoadCSV(file)
        val transE = TransE(ClassLoader.getSystemResource("params1.properties").path)
        transE.prepare(csv.entities, csv.relations, csv.triples).run()
        val cluster = transE.getCluster(3)
        println(cluster.centers().size)
        assertEquals(cluster.group(0), cluster.predict(transE.entityVec[0]))
        val mm = transE.getNearestNeighbour(cluster.center(0), 5)
        println("${mm[0].value}=${mm[0].distance}")
        println("${mm[4].value}=${mm[4].distance}")
    }

    @org.junit.Test
    fun clusterTest() {
        val transE = TransE()
        val entities = listOf("A", "B", "C", "D")
        assertEquals(4, entities.size)
        val relations = listOf("r1", "r2")
        assertEquals(2, relations.size)
        val triples = listOf(Triple("A", "B", "r1"), Triple("A", "C", "r1"), Triple("A", "D", "r2"))
        assertEquals(3, triples.size)
        transE.prepare(entities, relations, triples).run()
        val kMeans = KMeans.fit(transE.entityVec, 2, 100)
        val cluster = kMeans.group()
        println(cluster.size)
        for (i in cluster.indices) {
            println("${entities[i]}, $i, ${cluster[i]}")
        }
    }

    @org.junit.Test
    fun hierarchicalClusterTest() {
        val transE = TransE()
        val entities = listOf("A", "B", "C", "D")
        assertEquals(4, entities.size)
        val relations = listOf("r1", "r2")
        assertEquals(2, relations.size)
        val triples = listOf(Triple("A", "B", "r1"), Triple("A", "C", "r1"), Triple("A", "D", "r2"))
        assertEquals(3, triples.size)
        transE.prepare(entities, relations, triples).run()
        val proximity: Array<DoubleArray?> = arrayOfNulls(entities.size)
        for (i in 0 until entities.size) {
            proximity[i] = DoubleArray(i + 1)
            for (j in 0 until i) proximity[i]!![j] = EuclideanDistance().d(transE.entityVec[i], transE.entityVec[j])
        }
        val linkage = UPGMALinkage(proximity)
        val hc = HierarchicalClustering.fit(linkage)
        val y = hc.partition(3)

        println(y.size)
        for (i in y.indices) {
            println("${entities[i]}, $i, ${y[i]}")
        }
    }

    @org.junit.Test
    fun neighboursTest0() {
        val transE = TransE()
        val entities = listOf("A", "B", "C", "D")
        assertEquals(4, entities.size)
        val relations = listOf("r1", "r2")
        assertEquals(2, relations.size)
        val triples = listOf(Triple("A", "B", "r1"), Triple("A", "C", "r1"), Triple("A", "D", "r2"))
        assertEquals(3, triples.size)
        transE.prepare(entities, relations, triples).run()
        val neighbours = transE.getNeighbours("B", 0.0)
        //      println(neighbours)
        assertEquals(3, neighbours.size)
        //      assertEquals("A", neighbours.toList()[0].first)
    }

    @org.junit.Test
    fun classifyTest0() {
        val transE = TransE()
        val entities = listOf("A", "B", "C", "D")
        assertEquals(4, entities.size)
        val relations = listOf("r1", "r2")
        assertEquals(2, relations.size)
        val triples = listOf(Triple("A", "B", "r1"), Triple("A", "C", "r1"), Triple("A", "D", "r2"))
        assertEquals(3, triples.size)
        transE.prepare(entities, relations, triples).run()
        assert(transE.classify("A", "r1", "B", 10.0))
    }

    @org.junit.Test
    fun classifyTest1() {
        val file = ClassLoader.getSystemResource("graph.csv").path
        val csv = LoadCSV(file)
        val transE = TransE(ClassLoader.getSystemResource("params0.properties").path)
        transE.prepare(csv.entities, csv.relations, csv.triples)
        transE.run()
        assert(transE.classify("http://aaa.com/B", "http://ex.com/r1", "http://ex.com/C", 10.0))
        assert(!transE.classify("http://ex.com/A", "http://ex.com/r1", "http://ex.com/B", 0.1))
    }
}
