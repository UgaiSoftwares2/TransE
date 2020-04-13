package com.fujitsu.labs.transe.example

import com.fujitsu.labs.transe.*
import kotlin.system.exitProcess
import kotlin.system.measureTimeMillis
import mu.KotlinLogging
import org.apache.commons.cli.DefaultParser
import org.apache.commons.cli.HelpFormatter
import org.apache.commons.cli.Options

private val logger = KotlinLogging.logger {}

fun main(args: Array<String>) {
    val options = Options().apply {
        addOption("h", false, "display this help")
        addOption("s", true, "save vectors to file")
        addOption("l", true, "load vectors from file")
        addOption("e", true, "embedding algorithm (default:TransE) TransE, TransR, TransD")
        addOption("r", true, "format of RDF (default: TURTLE) TURTLE, N-TRIPLES, N3, RDF/XML, CSV or TSV")
        addOption("p", true, "property file")
    }
    val cmd = DefaultParser().parse(options, args)
    if (cmd.hasOption("h")) {
        val formatter = HelpFormatter()
        formatter.printHelp("TransEx [OPTIONS] graph.ttl trainData.csv", options)
        exitProcess(0)
    }
    val cmds = cmd.args
    logger.info("Start RDF Graph Loading...")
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
    logger.info("End RDF Graph Loading...")
    val transE: EmbeddingEx = if (cmd.hasOption("e")) {
        if (cmd.getOptionValue("e") == "TransE" ) {
            if (cmd.hasOption("p")) {
                TransEx(cmd.getOptionValue("p"))
            } else {
                TransEx()
            }
        } else if (cmd.getOptionValue("e") == "TransD" ) {
            if (cmd.hasOption("p")) {
                TransDx(cmd.getOptionValue("p"))
            } else {
                TransDx()
            }
        }else {
            if (cmd.hasOption("p")) {
                TransRx(cmd.getOptionValue("p"))
            } else {
                TransRx()
            }
        }
    } else {
        if (cmd.hasOption("p")) {
            TransEx(cmd.getOptionValue("p"))
        } else {
            TransEx()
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
        logger.info("Train CSV Loading...")
        transE.trainData = LoadTrain(cmds[1], '\t', transE.entity2id, transE.relation2id).trainData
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
            transE.trainData = LoadTrain(cmds[1], '\t', transE.entity2id, transE.relation2id).trainData
            val timeElapsed = measureTimeMillis {
                transE.run()
            }
            logger.info("End Learning (${timeElapsed}ms)")
        }
    }
}
