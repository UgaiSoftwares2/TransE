package com.fujitsu.labs.transe.example

import com.fujitsu.labs.transe.ComplEx
import com.fujitsu.labs.transe.Embedding
import com.fujitsu.labs.transe.ExtendedModel
import com.fujitsu.labs.transe.LoadCSV
import com.fujitsu.labs.transe.LoadQuery
import com.fujitsu.labs.transe.LoadRDF
import com.fujitsu.labs.transe.RDFModel
import com.fujitsu.labs.transe.TransE
import com.fujitsu.labs.transe.TransH
import com.fujitsu.labs.transe.TransR
import com.fujitsu.labs.transe.TransU
import com.fujitsu.labs.transe.TransUComplEx
import com.fujitsu.labs.transe.TransUTransH
import com.fujitsu.labs.transe.TransUTransR
import com.fujitsu.labs.transe.validateCsvModel
import com.fujitsu.labs.transe.validateRdfModel
import mu.KotlinLogging
import org.apache.commons.cli.DefaultParser
import org.apache.commons.cli.Options
import org.apache.commons.cli.help.HelpFormatter
import org.apache.jena.query.QueryExecutionFactory
import org.apache.jena.query.QueryFactory
import org.apache.jena.query.ResultSetFormatter
import kotlin.system.exitProcess
import kotlin.system.measureTimeMillis

private val logger = KotlinLogging.logger {}

private fun loadGraph(
    fileName: String,
    lang: String,
): RDFModel =
    when (lang) {
        "CSV" -> LoadCSV(fileName)
        "TSV" -> LoadCSV(fileName, '\t')
        else -> LoadRDF(fileName, lang)
    }

fun main(args: Array<String>) {
    val options =
        Options().apply {
            addOption("h", false, "display this help")
            addOption("s", true, "save vectors to file")
            addOption("l", true, "load vectors from file")
            addOption(
                "e",
                true,
                "embedding algorithm (default:TransE) TransE, TransH, TransR, TransU, TransUTransR, ComplEx, TransUComplEx, TransUTransH",
            )
            addOption("r", true, "format of RDF (default: TURTLE) TURTLE, N-TRIPLES, N3, RDF/XML, CSV or TSV")
            addOption("p", true, "property file")
            addOption("v", true, "validation graph for TransE / TransU / ComplEx / TransUComplEx (same input format)")
        }
    val cmd = DefaultParser().parse(options, args)
    if (cmd.hasOption("h")) {
        val formatter = HelpFormatter.builder().get()
        formatter.printHelp("TransE [OPTIONS] graph.ttl query.csv", null, options, null, false)
        exitProcess(0)
    }
    val cmds = cmd.args
    logger.info("Start RDF Graph Loading...")
    val lang = cmd.getOptionValue("r", "TURTLE")
    val csv = loadGraph(cmds[0], lang)
    logger.info("End RDF Graph Loading...")
    val transE: Embedding =
        when (cmd.getOptionValue("e")) {
            "TransH" -> if (cmd.hasOption("p")) TransH(cmd.getOptionValue("p")) else TransH()
            "TransR" -> if (cmd.hasOption("p")) TransR(cmd.getOptionValue("p")) else TransR()
            "TransUTransH" -> if (cmd.hasOption("p")) TransUTransH(cmd.getOptionValue("p")) else TransUTransH()
            "TransUTransR" -> if (cmd.hasOption("p")) TransUTransR(cmd.getOptionValue("p")) else TransUTransR()
            "ComplEx" -> if (cmd.hasOption("p")) ComplEx(cmd.getOptionValue("p")) else ComplEx()
            "TransUComplEx" -> if (cmd.hasOption("p")) TransUComplEx(cmd.getOptionValue("p")) else TransUComplEx()
            "TransU" -> if (cmd.hasOption("p")) TransU(cmd.getOptionValue("p")) else TransU()
            else -> if (cmd.hasOption("p")) TransE(cmd.getOptionValue("p")) else TransE()
        }
    require(!cmd.hasOption("v") || ((transE is TransE || transE is ComplEx) && !cmd.hasOption("l"))) {
        "Validation is supported when training TransE, TransU, ComplEx or TransUComplEx"
    }
    val validationTriples =
        cmd.getOptionValue("v")?.let { fileName ->
            val validation = loadGraph(fileName, lang)
            try {
                validation.triples.toList()
            } finally {
                validation.model.close()
            }
        }

    fun train() {
        when {
            transE is TransE && validationTriples != null -> transE.run(validationTriples)
            transE is ComplEx && validationTriples != null -> transE.run(validationTriples)
            else -> transE.run()
        }
    }
    if (cmd.hasOption("s")) {
        val entities = csv.entities
        val relations = csv.relations
        val triples = csv.triples
        logger.info("Start Preparing")
        var timeElapsed =
            measureTimeMillis {
                transE.prepare(entities, relations, triples)
            }
        logger.info("End Preparing (${timeElapsed}ms)")
        timeElapsed =
            measureTimeMillis {
                train()
            }
        logger.info("End Learning (${timeElapsed}ms)")
        transE.saveVectors(cmd.getOptionValue("s"))
    } else {
        if (cmd.hasOption("l")) {
            logger.info("Vector Loading...")
            transE.loadVectors(cmd.getOptionValue("l"))
            if (csv is LoadRDF) validateRdfModel(transE, csv)
            if (csv is LoadCSV) validateCsvModel(transE, csv)
        } else {
            val entities = csv.entities
            val relations = csv.relations
            val triples = csv.triples
            transE.prepare(entities, relations, triples)
            logger.info("Start Learning")
            val timeElapsed =
                measureTimeMillis {
                    train()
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
