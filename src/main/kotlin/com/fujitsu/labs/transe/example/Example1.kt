package com.fujitsu.labs.transe.example

import com.fujitsu.labs.transe.ComplEx
import com.fujitsu.labs.transe.DistMult
import com.fujitsu.labs.transe.Embedding
import com.fujitsu.labs.transe.Evaluater
import com.fujitsu.labs.transe.ExtendedModel
import com.fujitsu.labs.transe.LoadCSV
import com.fujitsu.labs.transe.LoadQuery
import com.fujitsu.labs.transe.LoadRDF
import com.fujitsu.labs.transe.TransD
import com.fujitsu.labs.transe.TransE
import com.fujitsu.labs.transe.TransH
import com.fujitsu.labs.transe.TransR
import mu.KotlinLogging
import org.apache.commons.cli.DefaultParser
import org.apache.commons.cli.HelpFormatter
import org.apache.commons.cli.Options
import org.apache.jena.query.QueryExecutionFactory
import org.apache.jena.query.QueryFactory
import org.apache.jena.query.ResultSetFormatter
import kotlin.system.exitProcess
import kotlin.system.measureTimeMillis

private val logger = KotlinLogging.logger {}

fun main(args: Array<String>) {
    val options =
        Options().apply {
            addOption("h", false, "display this help")
            addOption("t", false, "self test")
            addOption("u", true, "test")
            addOption("w", true, "candidates")
            addOption("s", true, "save vectors to file")
            addOption("l", true, "load vectors from file")
            addOption("e", true, "embedding algorithm (default:TransE) TransE, TransR, TransH, TransD, ComplEx or DistMult")
            addOption("r", true, "format of RDF (default: TURTLE) TURTLE, N-TRIPLES, N3, RDF/XML, CSV or TSV")
            addOption("p", true, "property file")
        }
    val cmd = DefaultParser().parse(options, args)
    if (cmd.hasOption("h")) {
        val formatter = HelpFormatter()
        formatter.printHelp("TransE [OPTIONS] graph.ttl [query.csv]", options)
        exitProcess(0)
    }
    val cmds = cmd.args
    logger.info { "Start RDF Graph Loading..." }
    val csv =
        if (cmd.hasOption("r")) {
            val lang = cmd.getOptionValue("r")
            when {
                lang.equals("CSV") -> LoadCSV(cmds[0])
                lang.equals("TSV") -> LoadCSV(cmds[0], '\t')
                else -> LoadRDF(cmds[0], lang)
            }
        } else {
            LoadRDF(cmds[0])
        }
    logger.info { "End RDF Graph Loading..." }
    val transE: Embedding =
        if (cmd.hasOption("e")) {
            when (cmd.getOptionValue("e")) {
                "DistMult" -> {
                    cmd.getOptionValue("p")?.let(::DistMult) ?: DistMult()
                }

                "ComplEx" -> {
                    cmd.getOptionValue("p")?.let(::ComplEx) ?: ComplEx()
                }

                "TransR" -> {
                    if (cmd.hasOption("p")) {
                        TransR(cmd.getOptionValue("p"))
                    } else {
                        TransR()
                    }
                }

                "TransD" -> {
                    if (cmd.hasOption("p")) {
                        TransD(cmd.getOptionValue("p"))
                    } else {
                        TransD()
                    }
                }

                "TransH" -> {
                    if (cmd.hasOption("p")) {
                        TransH(cmd.getOptionValue("p"))
                    } else {
                        TransH()
                    }
                }

                else -> {
                    if (cmd.hasOption("p")) {
                        TransE(cmd.getOptionValue("p"))
                    } else {
                        TransE()
                    }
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
        logger.info { "Start Preparing" }
        var timeElapsed =
            measureTimeMillis {
                transE.prepare(entities, relations, triples)
            }
        logger.info { "End Preparing (${timeElapsed}ms)" }
        timeElapsed =
            measureTimeMillis {
                transE.run()
            }
        logger.info { "End Learning (${timeElapsed}ms)" }
        transE.saveVectors(cmd.getOptionValue("s"))
    } else {
        if (cmd.hasOption("l")) {
            logger.info { "Vector Loading..." }
            transE.loadVectors(cmd.getOptionValue("l"))
        } else {
            val entities = csv.entities
            val relations = csv.relations
            val triples = csv.triples
            transE.prepare(entities, relations, triples)
            logger.info { "Start Learning" }
            val timeElapsed =
                measureTimeMillis {
                    transE.run()
                }
            logger.info { "End Learning (${timeElapsed}ms)" }
        }
        if (cmd.hasOption("t")) {
            val evaluater = Evaluater()
            val triples = csv.triples
            println(evaluater.evalTail(triples, transE))
        } else if (cmd.hasOption("u")) {
            val evaluater = Evaluater()
            val triples = LoadRDF(cmd.getOptionValue("u")).triples
            if (cmd.hasOption("w")) {
                val ctriples = LoadRDF(cmd.getOptionValue("w")).triples
                val candidates = mutableSetOf<String>()
                ctriples.forEach {
                    candidates.add(it.second)
                }
                println(evaluater.evalTail0(triples, candidates, transE))
            } else {
                println(evaluater.evalTail(triples, transE))
            }
        } else {
            logger.info { "Query CSV Loading..." }
            val queryObject = LoadQuery(cmds[1])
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
    }
}
