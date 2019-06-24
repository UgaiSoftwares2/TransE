package com.fujitsu.labs.transe

import org.assertj.core.api.Assertions.assertThat
import org.junit.Assert.assertTrue
import java.io.StringWriter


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
        val sw = StringWriter()
        csv.model.write(System.out, "TURTLE")
        csv.model.write(sw, "TURTLE")
        assertTrue(sw.toString().startsWith("<http://ex.com/C"))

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
        val sw = StringWriter()
        csv.model.write(System.out, "TURTLE")
        csv.model.write(sw, "TURTLE")
        assertTrue(sw.toString().startsWith("<http://aaa.com/B"))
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
            if (!ok) println("${it} : ${ok}")
        }
    }
}
