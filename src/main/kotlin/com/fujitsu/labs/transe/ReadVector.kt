package com.fujitsu.labs.transe

import com.opencsv.CSVParserBuilder
import com.opencsv.CSVReaderBuilder
import io.github.oshai.kotlinlogging.KotlinLogging
import java.io.BufferedReader
import java.io.FileReader

/**
 * CSVからグラフデータを読み込む.
 *
 * @constructor
 * CSVのファイル名を入力として、予測モジュールの入力を作成する
 * @param fileName ファイル名.
 */
class ReadVector(
    private val entityVector: String,
    private val relationVector: String,
    private val separator: Char = ',',
) {
    private val logger = KotlinLogging.logger {}

    init {

        logger.info { "--- Read line by line ---" }

        val parser =
            CSVParserBuilder()
                .withSeparator(separator)
                .withIgnoreQuotations(true)
                .build()
        var fileReader = BufferedReader(FileReader(entityVector))
        var csvReader =
            CSVReaderBuilder(fileReader)
                .withCSVParser(parser)
                .build()

        var record: Array<String>? = csvReader.readNext()
        while (record != null) {
            val current = record
            logger.debug { current[0] + " | " + current[1] + " | " + current[2] }
            val vec0 = DoubleArray(current.size - 1)
            for (i in 1 until current.size) {
                vec0[i - 1] = current[i].toDouble()
            }
            record = csvReader.readNext()
        }

        fileReader.close()
        csvReader.close()

        fileReader = BufferedReader(FileReader(relationVector))
        csvReader =
            CSVReaderBuilder(fileReader)
                .withCSVParser(parser)
                .build()
        record = csvReader.readNext()
        while (record != null) {
            val current = record
            logger.debug { current[0] + " | " + current[1] + " | " + current[2] }
            val vec0 = DoubleArray(current.size - 1)
            for (i in 1 until current.size) {
                vec0[i - 1] = current[i].toDouble()
            }
            record = csvReader.readNext()
        }

        fileReader.close()
        csvReader.close()
    }
}
