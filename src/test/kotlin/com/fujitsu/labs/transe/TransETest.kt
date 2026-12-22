package com.fujitsu.labs.transe

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.nd4j.linalg.factory.Nd4j
import smile.clustering.hclust
import smile.clustering.kmeans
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
        assertEquals(entities.toSet(), predict.keys)
        assertTrue(predict.values.all { it.isFinite() })
        assertEquals(predict.filterValues { it < 0.1 }, transE.predictTail("A", "r2", 0.1))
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
        assertEquals(entities.toSet(), predict.keys)
        assertTrue(predict.values.all { it.isFinite() })
        assertEquals(predict.filterValues { it < 0.1 }, transE.predictTail("A", "r2", 0.1))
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
        assertEquals(4, predict.size)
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
        assertEquals(tail.filterValues { it < exp.score }, transE.predict(exp.head, exp.relation, exp.tail, exp.varLocation, exp.score))
        assertEquals(
            relation.filterValues { it < exp.score },
            transE.predict(exp.head, exp.relation, "http://ex.com/D", "relation", exp.score),
        )
        assertEquals(head.filterValues { it < exp.score }, transE.predict(exp.head, exp.relation, "http://ex.com/D", "head", exp.score))
    }

    @org.junit.Test
    fun test11() {
        val file = ClassLoader.getSystemResource("graph.csv").path
        val csv = LoadCSV(file)
        val transE = TransE(ClassLoader.getSystemResource("params0.properties").path)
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
        assertEquals(tail.filterValues { it < exp.score }, transE.predict(exp.head, exp.relation, exp.tail, exp.varLocation, exp.score))
        assertEquals(
            relation.filterValues { it < exp.score },
            transE.predict(exp.head, exp.relation, "http://ex.com/D", "relation", exp.score),
        )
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
        assertEquals(tail.filterValues { it < exp.score }, transE.predict(exp.head, exp.relation, exp.tail, exp.varLocation, exp.score))
        assertEquals(
            relation.filterValues { it < exp.score },
            transE.predict(exp.head, exp.relation, "http://ex.com/D", "relation", exp.score),
        )
        assertEquals(head.filterValues { it < exp.score }, transE.predict(exp.head, exp.relation, "http://ex.com/D", "head", exp.score))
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
        val kMeans = kmeans(transE.entityVec, 2)
        val cluster = kMeans.centers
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
        val proximity: Array<DoubleArray> =
            Array(entities.size) { i ->
                DoubleArray(i + 1) { j ->
                    EuclideanDistance().d(transE.entityVec[i], transE.entityVec[j])
                }
            }
        // val linkage = UPGMALinkage(proximity)
        // val hc = hclust(proximity, "upgmc")
        val hc = hclust(transE.entityVec, EuclideanDistance(), "upgmc")
        val y = hc.partition(2)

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
    fun scoresAndClassificationUseConfiguredDistance() {
        for (l1 in listOf(true, false)) {
            val params = kotlin.io.path.createTempFile().toFile()
            params.deleteOnExit()
            params.writeText("n=2\nrate=0.01\nmethod=0\nmargin=1.0\nl1Flag=$l1\nnbatches=1\nnepoch=1\n")
            val model = TransE(params.path)
            model.entityNdMap0 =
                mapOf(
                    "A" to Nd4j.create(doubleArrayOf(0.0, 0.0)),
                    "B" to Nd4j.create(doubleArrayOf(2.0, 0.0)),
                    "C" to Nd4j.create(doubleArrayOf(1.1, 1.1)),
                )
            model.relationNdMap0 =
                mapOf(
                    "r" to Nd4j.create(doubleArrayOf(0.0, 0.0)),
                    "s" to Nd4j.create(doubleArrayOf(2.0, 0.0)),
                )
            val tails = model.predictTail0("A", "r")
            assertEquals(if (l1) listOf("A", "B", "C") else listOf("A", "C", "B"), tails.keys.toList())
            val expected = if (l1) 2.2 else kotlin.math.sqrt(2 * 1.1 * 1.1)
            assertEquals(expected, tails.getValue("C"), 1e-6)
            assertEquals(expected, model.predictHead0("r", "C").getValue("A"), 1e-6)
            assertEquals(expected, model.predictRelation0("A", "C").getValue("r"), 1e-6)
            assertEquals(if (l1) setOf("A") else setOf("A", "C"), model.predictTail("A", "r", 1.9).keys)
            assertEquals(!l1, model.classify("A", "r", "C", 1.9))
            assertTrue(model.classify("A", "s", "B", 0.1))
            assertFalse(model.classify("A", "r", "B", 0.1))
        }
    }

    @org.junit.Test
    fun entitiesAreUnitLengthAndRelationsAreNotConstrainedDuringLearning() {
        val params = kotlin.io.path.createTempFile().toFile()
        params.deleteOnExit()
        params.writeText("n=1\nrate=0.1\nmethod=0\nmargin=10.0\nl1Flag=true\nnbatches=1\nnepoch=1\n")
        val model =
            object : TransE(params.path) {
                override fun initializeVectors() {
                    entityVec = arrayOf(doubleArrayOf(1.0), doubleArrayOf(-1.0))
                    relationVec = arrayOf(doubleArrayOf(-1.0))
                }
            }
        model.prepare(listOf("A", "B"), listOf("r"), listOf(Triple("A", "B", "r"))).run()
        assertEquals(1.0, model.entityVec[0][0], 1e-12)
        assertEquals(-1.0, model.entityVec[1][0], 1e-12)
        assertEquals(1.2, model.predictTail0("A", "r").getValue("A"), 1e-6)
    }

    @org.junit.Test
    fun validationRestoresBestEpoch() {
        val params = kotlin.io.path.createTempFile().toFile()
        params.deleteOnExit()
        params.writeText("n=1\nrate=0.1\nmethod=0\nmargin=10.0\nl1Flag=true\nnbatches=1\nnepoch=5\n")
        val model =
            object : TransE(params.path) {
                override fun initializeVectors() {
                    entityVec = arrayOf(doubleArrayOf(1.0), doubleArrayOf(-1.0))
                    relationVec = arrayOf(doubleArrayOf(0.0))
                }
            }
        model.prepare(listOf("A", "B"), listOf("r"), listOf(Triple("A", "B", "r")))
        // Both possible corruptions are self-loops. The reverse validation fact has rank 2 at each epoch.
        model.run(listOf(Triple("B", "A", "r")), patience = 1)
        assertEquals(1.9, model.predictTail0("A", "r").getValue("B"), 1e-6)
    }
}
