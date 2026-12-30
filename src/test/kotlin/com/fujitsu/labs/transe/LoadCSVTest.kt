package com.fujitsu.labs.transe

import org.assertj.core.api.Assertions.assertThat
import org.junit.Assert.assertTrue

class LoadCSVTest {
    @org.junit.Test
    fun test1() {
        val file = ClassLoader.getSystemResource("graph.csv").path
        println(file)
        val csv = LoadCSV(file)
        assertThat(csv.model).isNotNull
        assertThat(csv.entities.size).isEqualTo(6)
        println("Entities : ${csv.entities}")
        assertThat(csv.relations.size).isEqualTo(3)
        println("Relations : ${csv.relations}")
        assertThat(csv.triples.size).isEqualTo(6)
        println("Triples : ${csv.triples}")
        val expected =
            org.apache.jena.rdf.model.ModelFactory
                .createDefaultModel()
        expected.add(
            expected.createResource("http://ex.com/A"),
            expected.createProperty("http://ex.com/r1"),
            expected.createResource("http://ex.com/B"),
        )
        expected.add(
            expected.createResource("http://ex.com/A"),
            expected.createProperty("http://ex.com/r1"),
            expected.createResource("http://ex.com/C"),
        )
        expected.add(
            expected.createResource("http://ex.com/C"),
            expected.createProperty("http://ex.com/r2"),
            expected.createResource("http://ex.com/D"),
        )
        expected.add(
            expected.createResource("http://ex.com/B"),
            expected.createProperty("http://ex.com/r3"),
            expected.createResource("http://ex.com/D"),
        )
        expected.add(
            expected.createResource("http://aaa.com/B"),
            expected.createProperty("http://ex.com/r3"),
            expected.createResource("http://aaa.com/D"),
        )
        expected.add(
            expected.createResource("http://ex.com/D"),
            expected.createProperty("http://ex.com/r2"),
            expected.createResource("http://ex.com/A"),
        )
        assertTrue(csv.model.isIsomorphicWith(expected))
    }

    @org.junit.Test
    fun test2() {
        val file = ClassLoader.getSystemResource("graph.tsv").path
        println(file)
        val csv = LoadCSV(file, '\t')
        assertThat(csv.model).isNotNull
        assertThat(csv.entities.size).isEqualTo(6)
        println("Entities : ${csv.entities}")
        assertThat(csv.relations.size).isEqualTo(3)
        println("Relations : ${csv.relations}")
        assertThat(csv.triples.size).isEqualTo(5)
        println("Triples : ${csv.triples}")
        val expected =
            org.apache.jena.rdf.model.ModelFactory
                .createDefaultModel()
        expected.add(
            expected.createResource("http://ex.com/A"),
            expected.createProperty("http://ex.com/r1"),
            expected.createResource("http://ex.com/B"),
        )
        expected.add(
            expected.createResource("http://ex.com/A"),
            expected.createProperty("http://ex.com/r1"),
            expected.createResource("http://ex.com/C"),
        )
        expected.add(
            expected.createResource("http://ex.com/C"),
            expected.createProperty("http://ex.com/r2"),
            expected.createResource("http://ex.com/D"),
        )
        expected.add(
            expected.createResource("http://ex.com/B"),
            expected.createProperty("http://ex.com/r3"),
            expected.createResource("http://ex.com/D"),
        )
        expected.add(
            expected.createResource("http://aaa.com/B"),
            expected.createProperty("http://ex.com/r3"),
            expected.createResource("http://aaa.com/D"),
        )
        assertTrue(csv.model.isIsomorphicWith(expected))
    }

    @org.junit.Test
    fun test3() {
        val trainText = "testdata/fb15k/train.txt"
        val trainData = LoadCSV(trainText, '\t')
        val testText = "testdata/fb15k/test.txt"
        val testData = LoadCSV(testText, '\t')
        println(testData.entities.size)
        println(testData.relations.size)
        testData.entities.forEach {
            val ok = trainData.entities.contains(it)
            if (!ok) println("$it : $ok")
        }
    }
}
