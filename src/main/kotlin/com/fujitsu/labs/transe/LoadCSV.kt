package com.fujitsu.labs.transe

import com.opencsv.CSVParserBuilder
import com.opencsv.CSVReaderBuilder
import java.io.BufferedReader
import java.io.FileReader
import mu.KotlinLogging
import org.apache.jena.rdf.model.Model
import org.apache.jena.rdf.model.ModelFactory
import java.io.FileInputStream
import java.io.InputStreamReader

/**
 * CSVからグラフデータを読み込む.
 *
 * @constructor
 * CSVのファイル名を入力として、予測モジュールの入力を作成する
 * @param fileName ファイル名.
 */
class LoadCSV(private val fileName: String, private val separator: Char = ',') : RDFModel {
    private val logger = KotlinLogging.logger {}
    /**
     * エンティティのリストを得る.
     */
    override val entities: List<String>
    override val relations: List<String>
    override val triples: List<Triple<String, String, String>>
    override val model: Model = ModelFactory.createDefaultModel()

    init {

        logger.info("--- Read line by line ---")
        val entityList: MutableList<String> = mutableListOf()
        val relationList: MutableList<String> = mutableListOf()
        val tripleList: MutableList<Triple<String, String, String>> = mutableListOf()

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
            logger.debug(record[0] + " | " + record[1] + " | " + record[2])
            entityList.add(record[0])
            entityList.add(record[2])
            relationList.add(record[1])
            tripleList.add(Triple(record[0], record[2], record[1]))
            var head = record[0]
            if (!head.startsWith("http")) {
                head = "http://ex.com/" + head
            }
            var relation = record[1]
            if (!relation.startsWith("http")) {
                relation = "http://ex.com/" + relation
            }
            var tail = record[2]
            if (!tail.startsWith("http")) {
                tail = "http://ex.com/" + tail
            }

            model.createResource(head).addProperty(model.createProperty(relation), model.createResource(tail))
            record = csvReader.readNext()
        }

        fileReader.close()
        csvReader.close()
        entities = entityList.distinct()
        relations = relationList.distinct()
        triples = tripleList.distinct()
    }
}
