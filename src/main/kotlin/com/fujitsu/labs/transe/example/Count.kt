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
        println("command [option] True.tsv False.tsv Total.tsv")
        exitProcess(0)
    }
    val executer = Count()
    val orig0 = executer.tsvLoad(args[0])
    val orig1 = executer.tsvLoad(args[1])
    val flag = !cmd.hasOption("f")
    val target = executer.annotationLoad(args[2])
    var tt = 0
    var tf = 0
    var ft = 0
    var ff = 0
    target.forEach {
        if(orig0.contains(it.key)) {
        if(it.value == true) {
            tt ++
        } else {
            tf ++
        }
        }
        if(orig1.contains(it.key)) {
            if(it.value == true) {
                ft ++
            } else {
                ff ++
            }

        }
    }
    println("TT: $tt, TF: $tf, FT: $ft, FF: $ff")

}

fun printTriple0(triple: Triple<String, String, String>) {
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
    println("${triple.first}\t${triple.second}\t${triple.third}")


}

class Count {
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
            val tri = Triple(record[0], record[1], record[2])
//            logger0.info { tri }
            ret.add(tri)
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
            if(record[0]!!.startsWith("〇")) {
                ret[tri] = true
            } else {
                ret[tri] = false
            }
            record = csvReader.readNext()
        }
        fileReader.close()
        csvReader.close()
        return ret
    }

}
