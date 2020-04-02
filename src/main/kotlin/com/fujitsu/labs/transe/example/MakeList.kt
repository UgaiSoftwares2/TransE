package com.fujitsu.labs.transe.example

import com.opencsv.CSVParserBuilder
import com.opencsv.CSVReaderBuilder
import java.io.*
import kotlin.system.exitProcess
import mu.KotlinLogging
import org.apache.commons.cli.DefaultParser
import org.apache.commons.cli.Options

fun main(args: Array<String>) {
    val logger = KotlinLogging.logger {}
    val options = Options().apply {
        addOption("t", false, "True Cases (default)")
        addOption("f", false, "False Cases")
        addOption("h", false, "Show this help")
    }
    val cmd = DefaultParser().parse(options, args)
    if (args.size == 0 || cmd.hasOption("h")) {
        println("command [option] Okajima.tsv Ugai.tsv")
        exitProcess(0)
    }
    val executer = MakeDiff()
    val orig = executer.tsvLoad(cmd.args[0])
    val flag = !cmd.hasOption("f")
    val target = executer.annotationLoad(cmd.args[1], flag)
    val same: MutableList<Triple<String, String, String>> = mutableListOf()
    val ugai: MutableList<Triple<String, String, String>> = mutableListOf()
    target.forEach {
        val index = orig.indexOf(it)
        if (index >= 0) {
            orig.removeAt(index)
            same.add(it)
        } else {
            ugai.add(it)
        }
    }

    println("Common")
    same.forEach {
        printTriple(it)
    }
    println("Okajima Only")
    orig.forEach {
        printTriple(it)
    }
    println("Ugai Only")
    ugai.forEach {
        printTriple(it)
    }
}

fun printTriple(triple: Triple<String, String, String>) {
    if (!triple.first.endsWith("基") &&
            !triple.first.endsWith("鎖") &&
            !triple.first.endsWith("核") &&
            !triple.first.endsWith("環") &&
            !triple.first.endsWith("結合") &&
            !triple.first.endsWith("骨格")) return
    if (triple.first.matches(Regex("[0-9].*"))) return
    if (triple.first.matches(Regex("[A-Z].*"))) return
    if (triple.first.matches(Regex("[a-z].*"))) return
    if (triple.first.matches(Regex(".*脂環.*"))) return
    if (triple.first.matches(Regex(".*油基.*"))) return
    if (triple.first.matches(Regex(".*扱基.*"))) return
    if (triple.first.matches(Regex(".*性基.*"))) return
    if (triple.first.matches(Regex(".*員環.*"))) return
    if (!triple.third.endsWith("点") &&
            !triple.third.endsWith("性") &&
            !triple.third.endsWith("度") &&
            !triple.third.endsWith("量") &&
            !triple.third.endsWith("率") &&
            !triple.third.endsWith("圧") &&
            !triple.third.endsWith("効果")) return
    if (triple.second.length > 5) return
    println("${triple.first}\t${triple.third}\t${triple.second}")
}

class MakeList {
    val logger0 = KotlinLogging.logger {}

    fun tsvLoad(fileName: String): MutableList<Triple<String, String, String>> {
        val ret: MutableList<Triple<String, String, String>> = mutableListOf()
        val fileReader = BufferedReader(InputStreamReader(FileInputStream(fileName), "UTF-8"))
        val parser = CSVParserBuilder()
                .withSeparator('\t')
                .withIgnoreQuotations(true)
                .build()
        val csvReader = CSVReaderBuilder(fileReader)
                .withCSVParser(parser)
                .build()

        var record: Array<String>? = csvReader.readNext()
        while (record != null) {
            val tri = Triple(record[1], record[2], record[3])
//            logger0.info { tri }
            ret.add(tri)
            record = csvReader.readNext()
        }
        fileReader.close()
        csvReader.close()
        return ret
    }

    fun annotationLoad(fileName: String, flag: Boolean): MutableList<Triple<String, String, String>> {
        val ret: MutableList<Triple<String, String, String>> = mutableListOf()
        val fileReader = BufferedReader(InputStreamReader(FileInputStream(fileName), "UTF-8"))
        val parser = CSVParserBuilder()
                .withSeparator('\t')
                .withIgnoreQuotations(true)
                .build()
        val csvReader = CSVReaderBuilder(fileReader)
                .withCSVParser(parser)
                .build()

        var record: Array<String>? = csvReader.readNext()
        while (record != null) {
            if ((flag && record[4] == "T") || (!flag && record[4] == "F")) {
                val tri = Triple(record[0], record[2], record[1])
                ret.add(tri)
            }
            record = csvReader.readNext()
        }
        fileReader.close()
        csvReader.close()
        return ret
    }
}
