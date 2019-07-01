package com.fujitsu.labs.transe.example

import com.fujitsu.labs.transe.TransE
import com.fujitsu.labs.transe.TransE2
import com.fujitsu.labs.transe.TransU
import com.fujitsu.labs.transe.TransR
import com.fujitsu.labs.transe.LoadRDF
import com.fujitsu.labs.transe.LoadCSV
import com.fujitsu.labs.transe.LoadQuery
import com.fujitsu.labs.transe.ExtendedModel
import com.fujitsu.labs.transe.Embedding
import org.apache.jena.query.QueryExecutionFactory
import org.apache.jena.query.QueryFactory
import org.apache.jena.query.ResultSetFormatter
import mu.KotlinLogging
import org.apache.commons.cli.HelpFormatter
import org.apache.commons.cli.Options
import org.apache.commons.cli.DefaultParser
import kotlin.system.exitProcess
import kotlin.system.measureTimeMillis

private val logger = KotlinLogging.logger {}

fun main(args: Array<String>) {
    val options = Options().apply {
        addOption("h", false, "display this help")
        addOption("s", true, "save vectors to file")
        addOption("l", true, "load vectors from file")
        addOption("e", true, "embedding algorithm (default:TransE) TransE, TransR, TransE2 or TransU")
        addOption("r", true, "format of RDF (default: TURTLE) TURTLE, N-TRIPLES, N3, RDF/XML, CSV or TSV")
        addOption("p", true, "property file")
    }
    val cmd = DefaultParser().parse(options, args)
    if (cmd.hasOption("h")) {
        val formatter = HelpFormatter()
        formatter.printHelp("TransE [OPTIONS] graph.ttl query.csv", options)
        exitProcess(0)
    }
    val cmds = cmd.args
    logger.info("Start RDF Graph Loading...")
    val csv =
            if (cmd.hasOption("r")) {
                val lang = cmd.getOptionValue("r")
                if (lang.equals("CSV")) {
                    LoadCSV(cmds[0])
                } else if (lang.equals("TSV")) {
                    LoadCSV(cmds[0], '\t')
                } else {
                    LoadRDF(cmds[0], lang)
                }
            } else {
                LoadRDF(cmds[0])
            }
    logger.info("End RDF Graph Loading...")
    val transE: Embedding =
            if (cmd.hasOption("e")) {
                if (cmd.getOptionValue("e").equals("TransR")) {
                    if (cmd.hasOption("p")) {
                        TransR(cmd.getOptionValue("p"))
                    } else {
                        TransR()
                    }
                } else if (cmd.getOptionValue("e").equals("TransE2")) {
                    if (cmd.hasOption("p")) {
                        TransE2(cmd.getOptionValue("p"))
                    } else {
                        TransE2()
                    }
                } else if (cmd.getOptionValue("e").equals("TransU")) {
                    if (cmd.hasOption("p")) {
                        TransU(cmd.getOptionValue("p"))
                    } else {
                        TransU()
                    }
                } else {
                    if (cmd.hasOption("p")) {
                        TransE(cmd.getOptionValue("p"))
                    } else {
                        TransE()
                    }
                }
            } else {
                if (cmd.hasOption("p")) {
                    TransE(cmd.getOptionValue("p"))
                } else {
                    TransE()
                }
            }
    if (cmd.hasOption("s")) {
        val entities = csv.entities
        val relations = csv.relations
        val triples = csv.triples
        logger.info("Start Preparing")
        var timeElapsed = measureTimeMillis {
            transE.prepare(entities, relations, triples)
        }
        logger.info("End Preparing (${timeElapsed}ms)")
        timeElapsed = measureTimeMillis {
            transE.run()
        }
        logger.info("End Learning (${timeElapsed}ms)")
        transE.saveVectors(cmd.getOptionValue("s"))
    } else {
        if (cmd.hasOption("l")) {
            logger.info("Vector Loading...")
            transE.loadVectors(cmd.getOptionValue("l"))
        } else {
            val entities = csv.entities
            val relations = csv.relations
            val triples = csv.triples
            transE.prepare(entities, relations, triples)
            logger.info("Start Learning")
            val timeElapsed = measureTimeMillis {
                transE.run()
            }
            logger.info("End Learning (${timeElapsed}ms)")
        }
        logger.info("Query CSV Loading...")
        val queryObject = LoadQuery(cmds[1])
        val exps = queryObject.exps
        val extendedModel = ExtendedModel(transE, csv.model, exps)
        val query = QueryFactory.create(queryObject.getQueryString())
        logger.info("Start Query Execution...")
        val resultSet = QueryExecutionFactory.create(query, extendedModel.model).execSelect()
        logger.info("End Query Execution...")
        ResultSetFormatter.out(System.out, resultSet, query)
        exps.forEach { exp ->
            print("Score of " + exp.valName + " = ")
            println(extendedModel.predictMap[exp.valName])
        }
    }
}
