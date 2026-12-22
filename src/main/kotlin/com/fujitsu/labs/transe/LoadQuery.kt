package com.fujitsu.labs.transe

import com.opencsv.CSVReader
import mu.KotlinLogging
import org.apache.jena.riot.out.NodeFmtLib
import org.apache.jena.sparql.util.NodeFactoryExtra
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
            logger.debug(record.first + " | " + record.second + " | " + record.third)
            addTriple(record.first, record.second, record.third)
            logger.debug(queryString)
        }
        queryString = "PREFIX ex: <http://ex.com/>\nSELECT * WHERE {\n $queryString}"
        logger.debug(queryString)
    }

    constructor(fileName: String) {
        logger.info("--- Read line by line ---")
        var fileReader = BufferedReader(FileReader(fileName))
        var csvReader = CSVReader(fileReader)

        var record: Array<String>? = csvReader.readNext()
        while (record != null) {
            logger.debug(record[0] + " | " + record[1] + " | " + record[2])
            addTriple(record[0], record[1], record[2])
            record = csvReader.readNext()
        }
        queryString = "PREFIX ex: <http://ex.com/>\nSELECT * WHERE {\n $queryString}"
        logger.debug(queryString)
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
            tail = fixObject(third)
            exps.add(Exp(head, graphIdentifier(second), objectIdentifier(third), head, "head", variable.second))
            queryString = queryString + "?$head $relation $tail .\n"
        } else if (isVar(second)) {
            val variable = parseVar(second)
            relation = variable.first
            head = fixURI(first)
            tail = fixObject(third)
            exps.add(Exp(graphIdentifier(first), relation, objectIdentifier(third), relation, "relation", variable.second))
            queryString = queryString + "$head ?$relation $tail .\n"
        } else if (isVar(third)) {
            logger.debug("Third")
            val variable = parseVar(third)
            tail = variable.first
            head = fixURI(first)
            relation = fixURI(second)
            exps.add(Exp(graphIdentifier(first), graphIdentifier(second), tail, tail, "tail", variable.second))
            queryString = queryString + "$head $relation ?$tail .\n"
        } else {
            head = fixURI0(first)
            relation = fixURI0(second)
            tail = if (isVar0(third)) third else fixObject(third)
            queryString = queryString + "$head $relation $tail .\n"
        }
        logger.debug(queryString)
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

    private fun objectIdentifier(str: String): String =
        if (str.startsWith('"')) {
            val node = NodeFactoryExtra.parseNode(str)
            require(node.isLiteral) { "Invalid RDF literal: $str" }
            NodeFmtLib.strNT(node)
        } else {
            graphIdentifier(str)
        }

    private fun fixObject(str: String): String {
        val identifier = objectIdentifier(str)
        return if (str.startsWith('"')) identifier else "<$identifier>"
    }

    private fun fixURI(str: String): String = "<${graphIdentifier(str)}>"

    private fun fixURI0(str: String): String = if (isVar0(str)) str else fixURI(str)
}
