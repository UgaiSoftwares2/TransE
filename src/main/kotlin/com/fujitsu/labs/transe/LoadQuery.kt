package com.fujitsu.labs.transe

import com.opencsv.CSVReader
import io.github.oshai.kotlinlogging.KotlinLogging
import java.io.BufferedReader
import java.io.FileReader

/**
 * CSVからQueryを読み込んで SPARQLの構文を生成する..
 */
class LoadQuery {
    /**
     * ロガー
     */
    private val logger = KotlinLogging.logger {}

    /**
     * CSVから生成された SPARQL 構文
     */
    private var queryString = ""

    /**
     * CSVから生成された予測構文
     */
    val exps: MutableList<Exp> = mutableListOf()

    constructor(triples: List<Triple<String, String, String>>) {
        triples.forEach { record ->
            logger.debug { record.first + " | " + record.second + " | " + record.third }
            addTriple(record.first, record.second, record.third)
            logger.debug { queryString }
        }
        queryString = "PREFIX ex: <http://ex.com/>\nSELECT * WHERE {\n $queryString}"
        logger.debug { queryString }
    }

    constructor(fileName: String) {
        logger.info { "--- Read line by line ---" }
        var fileReader = BufferedReader(FileReader(fileName))
        var csvReader = CSVReader(fileReader)

        var record: Array<String>? = csvReader.readNext()
        while (record != null) {
            val current = record
            logger.debug { current[0] + " | " + current[1] + " | " + current[2] }
            addTriple(current[0], current[1], current[2])
            record = csvReader.readNext()
        }
        queryString = "PREFIX ex: <http://ex.com/>\nSELECT * WHERE {\n $queryString}"
        logger.debug { queryString }
        fileReader.close()
        csvReader.close()
    }

    private fun addTriple(
        first: String,
        second: String,
        third: String,
    ) {
        val head: String
        val relation: String
        val tail: String
        if (isVar(first)) {
            val variable = parseVar(first)
            head = variable.first
            relation = fixURI(second)
            tail = fixURI(third)
            exps.add(Exp(head, second, third, head, "head", variable.second))
            queryString = queryString + "?$head $relation $tail .\n"
        } else if (isVar(second)) {
            val variable = parseVar(second)
            relation = variable.first
            head = fixURI(first)
            tail = fixURI(third)
            exps.add(Exp(first, relation, third, relation, "relation", variable.second))
            queryString = queryString + "$head ?$relation $tail .\n"
        } else if (isVar(third)) {
            logger.debug { "Third" }
            val variable = parseVar(third)
            tail = variable.first
            head = fixURI(first)
            relation = fixURI(second)
            exps.add(Exp(first, second, tail, tail, "tail", variable.second))
            queryString = queryString + "$head $relation ?$tail .\n"
        } else {
            head = fixURI0(first)
            relation = fixURI0(second)
            tail = fixURI0(third)
            queryString = queryString + "$head $relation $tail .\n"
        }
        logger.debug { queryString }
    }

    private fun isVar(str: String): Boolean = str.startsWith("??")

    private fun isVar0(str: String): Boolean = str.startsWith("?")

    private fun parseVar(str: String): Pair<String, Double> {
        val regex0 = """\s*\?\?(\S*)\s*\(([0-9.-]+)\)\s*""".toRegex()
        var result = regex0.matchEntire(str)
        if (result != null) {
            return Pair(result.groupValues[1], result.groupValues[2].toDouble())
        } else {
            result = """\s*\?\?(\S*)\s*""".toRegex().matchEntire(str)
            return Pair(result!!.groupValues[1], 0.0)
        }
    }

    fun getQueryString() = queryString

    private fun fixURI(str: String): String {
        if (!str.startsWith("http")) {
            return "ex:" + str
        } else {
            return "<$str>"
        }
    }

    private fun fixURI0(str: String): String {
        if (isVar0(str)) {
            return str
        } else if (!str.startsWith("http")) {
            return "ex:" + str
        } else {
            return "<$str>"
        }
    }
}
