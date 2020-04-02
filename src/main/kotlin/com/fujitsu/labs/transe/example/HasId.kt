package com.fujitsu.labs.transe.example

import com.opencsv.CSVParserBuilder
import com.opencsv.CSVReaderBuilder
import java.io.*
import kotlin.system.exitProcess
import mu.KotlinLogging
import org.apache.commons.cli.DefaultParser
import org.apache.commons.cli.Options
import sun.font.TrueTypeFont
import javax.jms.TransactionInProgressRuntimeException


fun main(args: Array<String>) {
    val logger = KotlinLogging.logger {}
    val options = Options().apply {
        addOption("t", false, "True Cases (default)")
        addOption("f", false, "False Cases")
        addOption("h", false, "Show this help")
    }
    val cmd = DefaultParser().parse(options, args)
    if (args.size == 0 || cmd.hasOption("h")) {
        println("command [option] hasId.tsv Total.tsv")
        exitProcess(0)
    }
    val executer = HasId()
    val orig0 = executer.tsvLoad(cmd.args[0])
    val flag = !cmd.hasOption("f")
    val target = executer.annotationLoad(cmd.args[1])
    target.forEach {
        if (orig0.contains(it.key.first) && flag) {
            if(it.value) {
            println("〇\t${it.key.first}\t${it.key.second}\t${it.key.third}")
            } else {
            println("×\t${it.key.first}\t${it.key.second}\t${it.key.third}")
            }
        }
        if (!orig0.contains(it.key.first) && !flag) {
            if(it.value) {
            println("〇\t${it.key.first}\t${it.key.second}\t${it.key.third}")
            } else {
            println("×\t${it.key.first}\t${it.key.second}\t${it.key.third}")
            }
        }

    }
}

class HasId {
    val logger0 = KotlinLogging.logger {}

    fun tsvLoad(fileName: String): MutableSet<String> {
        val ret: MutableSet<String> = mutableSetOf()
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
            ret.add(record[0])
            record = csvReader.readNext()
        }
        fileReader.close()
        csvReader.close()
        return ret

    }


    fun annotationLoad(fileName: String): MutableMap<Triple<String, String, String>, Boolean> {
        val ret: MutableMap<Triple<String, String, String>, Boolean> = mutableMapOf()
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
            ret[tri] = record[0].startsWith("〇")
            record = csvReader.readNext()
        }
        fileReader.close()
        csvReader.close()
        return ret
    }

}
