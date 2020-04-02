package com.fujitsu.labs.transe

import com.opencsv.CSVParserBuilder
import com.opencsv.CSVReaderBuilder
import java.io.BufferedReader
import java.io.FileInputStream
import java.io.InputStreamReader
import mu.KotlinLogging

/**
 * CSVからグラフデータを読み込む.
 *
 * @constructor
 * CSVのファイル名を入力として、予測モジュールの入力を作成する
 * @param fileName ファイル名.
 */
class LoadTrain(
    private val fileName: String,
    private val separator: Char = ',',
    private val entity2id: MutableMap<String, Int>,
    private val relation2id: MutableMap<String, Int>
) {
    private val logger = KotlinLogging.logger {}

    val trainData: MutableMap<Triple<Int, Int, Int>, Int> = mutableMapOf()
    val unknownData: MutableList<Triple<Int, Int, Int>> = mutableListOf()

    init {

        logger.info("--- Read line by line ---")
        val fileReader = BufferedReader(InputStreamReader(FileInputStream(fileName), "UTF-8"))
        val parser = CSVParserBuilder()
                .withSeparator(separator)
                .withIgnoreQuotations(true)
                .build()
        val csvReader = CSVReaderBuilder(fileReader)
                .withCSVParser(parser)
                .build()

        var record: Array<String>? = csvReader.readNext()
        while (record != null) {
            logger.debug("${record[0]} | ${record[1]} | ${record[2]} | ${record[3]}")
            println("${record[0]} | ${record[1]} | ${record[2]} | ${record[3]}")
            when {
                record[0].startsWith("〇") -> {
                    trainData[Triple(entity2id[record[1]]!!, relation2id[record[3]]!!, entity2id[record[2]]!!)] = 1
            println("T:${record[0]} | ${record[1]} | ${record[2]} | ${record[3]}")
                }
                record[0].startsWith("○") -> {
                    trainData[Triple(entity2id[record[1]]!!, relation2id[record[3]]!!, entity2id[record[2]]!!)] = 1
            println("T:${record[0]} | ${record[1]} | ${record[2]} | ${record[3]}")
                }
                record[0].startsWith("×") -> {
                    trainData[Triple(entity2id[record[1]]!!, relation2id[record[3]]!!, entity2id[record[2]]!!)] = 0
            println("F:${record[0]} | ${record[1]} | ${record[2]} | ${record[3]}")
                }
                record[0].startsWith("T") -> {
                    trainData[Triple(entity2id[record[1]]!!, relation2id[record[2]]!!, entity2id[record[3]]!!)] = 1
            println("T:${record[0]} | ${record[1]} | ${record[2]} | ${record[3]}")
                }
                record[0].startsWith("F") -> {
                    trainData[Triple(entity2id[record[1]]!!, relation2id[record[2]]!!, entity2id[record[3]]!!)] = 0
            println("F:${record[0]} | ${record[1]} | ${record[2]} | ${record[3]}")
                }
                record[0].startsWith("O") -> {
                    trainData[Triple(entity2id[record[1]]!!, relation2id[record[2]]!!, entity2id[record[3]]!!)] = 2
            println("O:${record[0]} | ${record[1]} | ${record[2]} | ${record[3]}")
                }
                else -> {
                    if (record.size == 4) {
                        unknownData.add(Triple(entity2id[record[1]]!!, relation2id[record[3]]!!, entity2id[record[2]]!!))
                    } else if (record.size == 3) {
                        unknownData.add(Triple(entity2id[record[0]]!!, relation2id[record[2]]!!, entity2id[record[1]]!!))
                    } else {
            println("${record[0]} | ${record[1]} | ${record[2]} | ${record[3]}")
                    }
                }
            }
            record = csvReader.readNext()
        println(trainData.size)
        }

        fileReader.close()
        csvReader.close()
        println(trainData.size)
    }
}
