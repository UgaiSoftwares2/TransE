package com.fujitsu.labs.transe

import org.assertj.core.api.Assertions

class LoadTrainTest {
    @org.junit.Test
    fun test1() {
        val file = ClassLoader.getSystemResource("graph.csv").path
        println(file)
        val csv = LoadCSV(file)
        Assertions.assertThat(csv.model).isNotNull
        Assertions.assertThat(csv.entities.size).isEqualTo(6)
        println("Entities : ${csv.entities}")
        Assertions.assertThat(csv.relations.size).isEqualTo(3)
        println("Relations : ${csv.relations}")
        Assertions.assertThat(csv.triples.size).isEqualTo(6)
        println("Triples : ${csv.triples}")
        val entities = csv.entities
        val relations = csv.relations
        val triples = csv.triples
        val transE = TransEx(ClassLoader.getSystemResource("params2.properties").path)
        transE.prepare(entities, relations, triples)

        val file0 = ClassLoader.getSystemResource("train.csv").path
        println(file0)
        val train = LoadTrain(file0, ',', transE.entity2id, transE.relation2id)
        println(train.trainData.size)
        train.trainData.forEach {
            println(it.key)
            println(it.value)
        }
        transE.trainData = train.trainData
        transE.run()
    }

    @org.junit.Test
    fun test2() {
        val file = ClassLoader.getSystemResource("graph.csv").path
        println(file)
        val csv = LoadCSV(file)
        Assertions.assertThat(csv.model).isNotNull
        Assertions.assertThat(csv.entities.size).isEqualTo(6)
        println("Entities : ${csv.entities}")
        Assertions.assertThat(csv.relations.size).isEqualTo(3)
        println("Relations : ${csv.relations}")
        Assertions.assertThat(csv.triples.size).isEqualTo(6)
        println("Triples : ${csv.triples}")
        val entities = csv.entities
        val relations = csv.relations
        val triples = csv.triples
        val transE = TransRx(ClassLoader.getSystemResource("params2.properties").path)
        transE.prepare(entities, relations, triples)

        val file0 = ClassLoader.getSystemResource("train.csv").path
        println(file0)
        val train = LoadTrain(file0, ',', transE.entity2id, transE.relation2id)
        println(train.trainData.size)
        train.trainData.forEach {
            println(it.key)
            println(it.value)
        }
        transE.trainData = train.trainData
        transE.run()
    }

    @org.junit.Test
    fun test3() {
        val file = ClassLoader.getSystemResource("graph.csv").path
        println(file)
        val csv = LoadCSV(file)
        Assertions.assertThat(csv.model).isNotNull
        Assertions.assertThat(csv.entities.size).isEqualTo(6)
        println("Entities : ${csv.entities}")
        Assertions.assertThat(csv.relations.size).isEqualTo(3)
        println("Relations : ${csv.relations}")
        Assertions.assertThat(csv.triples.size).isEqualTo(6)
        println("Triples : ${csv.triples}")
        val entities = csv.entities
        val relations = csv.relations
        val triples = csv.triples
        val transE = TransDx(ClassLoader.getSystemResource("params2.properties").path)
        transE.prepare(entities, relations, triples)

        val file0 = ClassLoader.getSystemResource("train.csv").path
        println(file0)
        val train = LoadTrain(file0, ',', transE.entity2id, transE.relation2id)
        println(train.trainData.size)
        train.trainData.forEach {
            println(it.key)
            println(it.value)
        }
        transE.trainData = train.trainData
        transE.run()
    }

}
