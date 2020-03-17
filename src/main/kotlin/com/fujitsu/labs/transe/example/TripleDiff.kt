package com.fujitsu.labs.transe.example

import com.opencsv.CSVParserBuilder
import com.opencsv.CSVReaderBuilder
import java.io.*
import kotlin.system.exitProcess


fun main(args: Array<String>) {
    if(args.size == 0) {
        println("command orig.tsv diff.tsv")
        exitProcess(0)
    }
    val executer = TripleDiff()
    val orig = executer.tsvLoad(args[0])
    val target = executer.annotationLoad(args[1])
    target.forEach {
        val index = orig.indexOf(it)
        if(index >= 0) {
            orig.removeAt(index)
        }
    }

    orig.forEach {
        println("${it.first}\t${it.second}\t${it.third}")
    }
}

class TripleDiff {

    fun tsvLoad(fileName: String) : MutableList<Triple<String, String, String>> {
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
            ret.add(Triple(record[0], record[1], record[2]))
            record = csvReader.readNext()
        }
        fileReader.close()
        csvReader.close()
        return ret

    }


    fun annotationLoad(fileName: String) : MutableList<Triple<String, String, String>> {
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
            ret.add(Triple(record[1], record[2], record[3]))
            record = csvReader.readNext()
        }
        fileReader.close()
        csvReader.close()
        return ret

    }

}