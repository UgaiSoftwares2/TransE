package com.fujitsu.labs.transe.example

import com.fujitsu.labs.transe.Embedding
import com.fujitsu.labs.transe.ExtendedModel
import com.fujitsu.labs.transe.LoadQuery
import com.fujitsu.labs.transe.LoadRDF
import com.fujitsu.labs.transe.ReadVector
import com.fujitsu.labs.transe.TransE
import io.github.oshai.kotlinlogging.KotlinLogging
import org.apache.commons.cli.DefaultParser
import org.apache.commons.cli.HelpFormatter
import org.apache.commons.cli.Options
import org.apache.jena.query.QueryExecutionFactory
import org.apache.jena.query.QueryFactory
import org.apache.jena.query.ResultSetFormatter
import kotlin.system.exitProcess

private val logger = KotlinLogging.logger {}

fun main(args: Array<String>) {
    val options =
        Options().apply {
            addOption("h", false, "display this help")
            addOption("l", true, "load vectors from file")
            addOption("r", true, "format of RDF (default: TURTLE) TURTLE, N-TRIPLES, N3, RDF/XML, CSV or TSV")
        }
    val cmd = DefaultParser().parse(options, args)
    if (cmd.hasOption("h")) {
        val formatter = HelpFormatter()
        formatter.printHelp("TransE [OPTIONS] entityMap.csv relationMap.csv rdf.ttl query.csv", options)
        exitProcess(0)
    }
    val cmds = cmd.args
    logger.info { "Start RDF Graph Loading... ${cmds[2]}" }
    val csv =
        if (cmd.hasOption("r")) {
            LoadRDF(cmds[2], cmd.getOptionValue("r"))
        } else {
            LoadRDF(cmds[2])
        }
    logger.info { "End RDF Graph Loading..." }
    val transE: Embedding = TransE()
    val readVector = ReadVector(cmds[0], cmds[1])
//    transE.entityNdMap0 = readVector.entityMap
//    transE.relationNdMap0 = readVector.relationMap
    logger.info { "Query CSV Loading..." }
    val queryObject = LoadQuery(cmds[3])
    val exps = queryObject.exps
    val extendedModel = ExtendedModel(transE, csv.model, exps)
    val query = QueryFactory.create(queryObject.getQueryString())
    logger.info { "Start Query Execution..." }
    val resultSet = QueryExecutionFactory.create(query, extendedModel.model).execSelect()
    logger.info { "End Query Execution..." }
    ResultSetFormatter.out(System.out, resultSet, query)
    exps.forEach { exp ->
        print("Score of " + exp.valName + " = ")
        println(extendedModel.predictMap[exp.valName])
    }
}
