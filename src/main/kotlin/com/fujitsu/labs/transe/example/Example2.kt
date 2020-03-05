package com.fujitsu.labs.transe.example

import com.fujitsu.labs.transe.Embedding
import com.fujitsu.labs.transe.LoadRDF
import com.fujitsu.labs.transe.TransE
import kotlin.system.exitProcess
import mu.KotlinLogging
import org.apache.commons.cli.DefaultParser
import org.apache.commons.cli.HelpFormatter
import org.apache.commons.cli.Options
import org.apache.jena.query.QueryExecutionFactory
import org.apache.jena.query.QueryFactory
import org.apache.jena.query.ResultSetFormatter
import java.io.BufferedReader
import java.io.FileInputStream
import java.io.InputStreamReader

private val logger = KotlinLogging.logger {}

fun main(args: Array<String>) {
    val options = Options().apply {
        addOption("h", false, "display this help")
        addOption("r", true, "format of RDF (default: TURTLE) TURTLE, N-TRIPLES, N3, RDF/XML")
    }
    val cmd = DefaultParser().parse(options, args)
    if (cmd.hasOption("h")) {
        val formatter = HelpFormatter()
        formatter.printHelp("TransE [OPTIONS] rdf.ttl rdf.bin query.sparql", options)
        exitProcess(0)
    }
    val cmds = cmd.args
    logger.info("Start RDF Graph Loading... ${cmds[0]}")
    val rdf =
            if (cmd.hasOption("r")) {
                LoadRDF(cmds[0], cmd.getOptionValue("r"))
            } else {
                LoadRDF(cmds[0])
            }
    logger.info("End RDF Graph Loading...")
    val transE: Embedding = TransE()
    transE.loadVectors(cmds[1])
    logger.info("Query Loading...")
    val queryString = StringBuilder()
    val reader = BufferedReader(InputStreamReader(FileInputStream(cmds[2]), "UTF-8"))
    var s = reader.readLine()
    while(s!=null) {
        queryString.append(s).append("\n")
        s = reader.readLine()
    }
    reader.close()
    val query = QueryFactory.create(queryString.toString())
    logger.info("Start Query Execution...")
    val resultSet = QueryExecutionFactory.create(query, rdf.model).execSelect()
    logger.info("End Query Execution...")
    ResultSetFormatter.out(System.out, resultSet, query)
}
