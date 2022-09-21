package com.fujitsu.labs.transe

import org.junit.Assert

class TransRTest {
    @org.junit.Test
    fun he2() {
        val transE = TransR()
        val entities = listOf("A", "B", "C", "D")
        Assert.assertEquals(4, entities.size)
        val relations = listOf("r1", "r2")
        Assert.assertEquals(2, relations.size)
        val triples = listOf(Triple("A", "B", "r1"), Triple("A", "C", "r1"), Triple("A", "D", "r2"))
        Assert.assertEquals(3, triples.size)
        transE.prepare(entities, relations, triples)
        transE.run()
        println(transE.entityVec[0].toList())
    }
}
