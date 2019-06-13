package com.fujitsu.labs.transe

import org.assertj.core.api.Assertions.assertThat
import org.junit.Assert.assertTrue

class LoadQueryTest {
    @org.junit.Test
    fun test1() {
        val query = LoadQuery(ClassLoader.getSystemResource("query.csv").path)
        println(query.getQueryString())
        assertTrue(query.getQueryString().startsWith("PREFIX ex: <http:"))
        println(query.exps)
        assertThat(query.exps.size).isEqualTo(2)
        assertThat(query.exps[0]).isEqualTo(Exp("C", "r2", "TAIL", "TAIL", "tail", -1.1))
    }

    @org.junit.Test
    fun test2() {
        val query = LoadQuery(ClassLoader.getSystemResource("query2.csv").path)
        println(query.getQueryString())
        assertTrue(query.getQueryString().startsWith("PREFIX ex: <http:"))
        println(query.exps)
        assertThat(query.exps.size).isEqualTo(2)
        assertThat(query.exps[0]).isEqualTo(Exp("http://ex.com/C", "http://ex.com/r2", "TAIL", "TAIL", "tail", -1.1))
    }

}