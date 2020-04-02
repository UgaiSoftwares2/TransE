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
        addOption("f", false, "False Cases (default)")
        addOption("h", false, "False Cases (default)")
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

        println("Common: ${same.size}")
    same.forEach {
        println("${it.first}\t${it.second}\t${it.third}")
    }

        println("Okajima Only")
    orig.forEach {
        println("${it.first}\t${it.second}\t${it.third}")
    }
        println("Ugai Only")
    ugai.forEach {
        println("${it.first}\t${it.second}\t${it.third}")
    }
}

class MakeDiff {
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
