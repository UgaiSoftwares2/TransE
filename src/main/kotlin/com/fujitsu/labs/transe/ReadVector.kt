package com.fujitsu.labs.transe

import com.opencsv.CSVParserBuilder
import com.opencsv.CSVReaderBuilder
import mu.KotlinLogging
import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.factory.Nd4j
import java.io.BufferedReader
import java.io.FileReader

/**
 * CSVからグラフデータを読み込む.
 *
 * @constructor
 * CSVのファイル名を入力として、予測モジュールの入力を作成する
 * @param fileName ファイル名.
 */
class ReadVector(private val entityVector: String, private val relationVector: String, private val separator: Char = ',') {
    private val logger = KotlinLogging.logger {}
    val entityMap: MutableMap<String, INDArray> = mutableMapOf()
    val relationMap: MutableMap<String, INDArray> = mutableMapOf()

    init {

        logger.info("--- Read line by line ---")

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
            logger.debug(record[0] + " | " + record[1] + " | " + record[2])
            val vec0 = DoubleArray(record.size - 1)
            for (i in 1 until record.size) {
                vec0[i - 1] = record[i].toDouble()
            }
            entityMap[record[0]] = Nd4j.create(arrayOf(vec0))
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
            logger.debug(record[0] + " | " + record[1] + " | " + record[2])
            val vec0 = DoubleArray(record.size - 1)
            for (i in 1 until record.size) {
                vec0[i - 1] = record[i].toDouble()
            }
            relationMap[record[0]] = Nd4j.create(arrayOf(vec0))
            record = csvReader.readNext()
        }

        fileReader.close()
        csvReader.close()
    }
}
