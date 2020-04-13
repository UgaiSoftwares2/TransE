package com.fujitsu.labs.transe.example

import com.fujitsu.labs.transe.*
import kotlin.system.exitProcess
import mu.KotlinLogging
import org.apache.commons.cli.DefaultParser
import org.apache.commons.cli.HelpFormatter
import org.apache.commons.cli.Options
import smile.math.distance.EuclideanDistance

private val logger = KotlinLogging.logger {}

fun main(args: Array<String>) {
    val euc = EuclideanDistance()
    val options = Options().apply {
        addOption("h", false, "display this help")
        addOption("e", true, "embedding algorithm (default:TransE) TransE, TransR, TransD")
        addOption("r", true, "format of RDF (default: TURTLE) TURTLE, N-TRIPLES, N3, RDF/XML, CSV or TSV")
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
    logger.info("List generation started...")
    val mapLocal: MutableMap<Triple<Int, Int, Int>, Double> = mutableMapOf()
    tData.unknownData.forEach {
        mapLocal[it] = transE.getHeadDistance(it.first,it.second,it.third)
    }
    mapLocal.toList().sortedBy { it.second }.take(100).forEach {
        println("${transE.id2entity[it.first.first]}\t${transE.id2entity[it.first.third]}\t${transE.id2relation[it.first.second]}\t${it.second}\tT")
    }

    mapLocal.toList().sortedByDescending { it.second }.take(100).forEach {
        println("${transE.id2entity[it.first.first]}\t${transE.id2entity[it.first.third]}\t${transE.id2relation[it.first.second]}\t${it.second}\tF")
    }
}

fun arraySub(d1: DoubleArray, d2: DoubleArray): DoubleArray {
    val ret = DoubleArray(d1.size)
    for (i in 0 until d1.size) {
        ret[i] = d1[i] - d2[i]
    }
    return ret
}
