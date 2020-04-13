package com.fujitsu.labs.transe.example

import com.fujitsu.labs.transe.*
import kotlin.system.exitProcess
import mu.KotlinLogging
import org.apache.commons.cli.DefaultParser
import org.apache.commons.cli.HelpFormatter
import org.apache.commons.cli.Options

private val logger = KotlinLogging.logger {}

fun main(args: Array<String>) {
    val options = Options().apply {
        addOption("h", false, "display this help")
        addOption("r", true, "format of RDF (default: TURTLE) TURTLE, N-TRIPLES, N3, RDF/XML, CSV or TSV")
        addOption("e", true, "embedding algorithm (default:TransE) TransE, TransR, TransD")
        addOption("p", true, "property file")
    }
    val cmd = DefaultParser().parse(options, args)
    if (args.size == 0 || cmd.hasOption("h")) {
        val formatter = HelpFormatter()
        formatter.printHelp("TransEx [OPTIONS] vector.bin evalData.csv", options)
        exitProcess(0)
    }
    val cmds = cmd.args
    logger.info("Start RDF Graph Loading...")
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
        } else {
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
    logger.info("Vector Loading...")
    transE.loadVectors(cmds[0])
    logger.info("Evaluation Data Loading...")
    val tData = LoadTrain(cmds[1], '\t', transE.entity2id, transE.relation2id)
    val evalData = tData.trainData
    var positiveNum = 0
    var negativeNum = 0
    var positiveHitOne = 0
    var negativeHitOne = 0
    var positiveHitTen = 0
    var negativeHitTen = 0
    var positiveMRR = 0.0
    var negativeMRR = 0.0
    logger.info("Evaluation started...")
    evalData.filter { it.value == 1 || it.value == 0 }.forEach {
        val triple: Triple<Int, Int, Int> = it.key
        val predict = transE.predictHead0(transE.id2relation[triple.second]!!, transE.id2entity[triple.third]!!)
        val pindex = predict.keys.indexOf(transE.id2entity[triple.first]!!) + 1
        if (it.value == 1) {
            positiveNum++
            if (pindex == 1) {
                positiveHitOne++
            }
            if (pindex <= 10) {
                positiveHitTen++
            }
            positiveMRR += (1.0 / pindex)
        } else if (it.value == 0) {
            negativeNum++
            if (pindex == 1) {
                negativeHitOne++
            }
            if (pindex <= 10) {
                negativeHitTen++
            }
            negativeMRR += (1.0 / pindex)
        }
    }
    println("positiveNum: $positiveNum")
    println("negativeNum: $negativeNum")
    println("positiveHitOne: ${100.0 * positiveHitOne / positiveNum}")
    println("negativeHitOne: ${100.0 * negativeHitOne / negativeNum}")
    println("positiveHitTen: ${100.0 * positiveHitTen / positiveNum}")
    println("negativeHitTen: ${100.0 * negativeHitTen / negativeNum}")
    println("positiveMRR(Mean Reciprocal Rank): ${positiveMRR / positiveNum}")
    println("negativeMRR(Mean Reciprocal Rank): ${negativeMRR / negativeNum}")

    var unknownNum = 0
    var unknownHitOne = 0
    var unknownHitTen = 0
    var unknownMRR = 0.0
    logger.info("Evaluation Unknown started...")
        tData.unknownData.forEach {
                val triple: Triple<Int, Int, Int> = it
                val predict = transE.predictHead0(transE.id2relation[triple.second]!!, transE.id2entity[triple.third]!!)
                val pindex = predict.keys.indexOf(transE.id2entity[triple.first]!!) + 1
                    unknownNum++
                if (pindex == 1) {
                    unknownHitOne++
                }
                if (pindex <= 10) {
                        unknownHitTen++
                }
                    unknownMRR += (1.0 / pindex)
        }

    println("unknownNum: $unknownNum")
    println("unknownHitOne: ${100.0 * unknownHitOne / unknownNum}")
    println("unknownHitTen: ${100.0 * unknownHitTen / unknownNum}")
    println("unknownMRR(Mean Reciprocal Rank): ${unknownMRR / unknownNum}")
}
