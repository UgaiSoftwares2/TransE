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
        assertTrue(
            csv.model.contains(
                csv.model.createResource("http://ex.com/C"),
                csv.model.createProperty("http://ex.com/r2"),
                csv.model.createResource("http://ex.com/D"),
            ),
        )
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
        assertTrue(
            csv.model.contains(
                csv.model.createResource("http://aaa.com/B"),
                csv.model.createProperty("http://ex.com/r3"),
                csv.model.createResource("http://aaa.com/D"),
            ),
        )
    }
}
