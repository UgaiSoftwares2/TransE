package com.fujitsu.labs.transe

import com.opencsv.CSVParserBuilder
import com.opencsv.CSVReaderBuilder
import io.github.oshai.kotlinlogging.KotlinLogging
import org.apache.jena.rdf.model.Model
import org.apache.jena.rdf.model.ModelFactory
import java.io.BufferedReader
import java.io.FileReader

/**
 * CSVからグラフデータを読み込む.
 *
 * @constructor
 * CSVのファイル名を入力として、予測モジュールの入力を作成する
 * @param fileName ファイル名.
 */
class LoadCSV(
    private val fileName: String,
    private val separator: Char = ',',
) : RDFModel {
    private val logger = KotlinLogging.logger {}

    /**
     * エンティティのリストを得る.
     */
    override val entities: List<String>
    override val relations: List<String>
    override val triples: List<Triple<String, String, String>>
    override val model: Model = ModelFactory.createDefaultModel()

    init {

        logger.info { "--- Read line by line ---" }
        val entityList: MutableList<String> = mutableListOf()
        val relationList: MutableList<String> = mutableListOf()
        val tripleList: MutableList<Triple<String, String, String>> = mutableListOf()

        val fileReader = BufferedReader(FileReader(fileName))
        val parser =
            CSVParserBuilder()
                .withSeparator(separator)
                .withIgnoreQuotations(true)
                .build()
        val csvReader =
            CSVReaderBuilder(fileReader)
                .withCSVParser(parser)
                .build()

        var record: Array<String>? = csvReader.readNext()
        while (record != null) {
            val current = record
            logger.debug { current[0] + " | " + current[1] + " | " + current[2] }
            entityList.add(current[0])
            entityList.add(current[2])
            relationList.add(current[1])
            tripleList.add(Triple(current[0], current[2], current[1]))
            var head = current[0]
            if (!head.startsWith("http")) {
                head = "http://ex.com/" + head
            }
            var relation = current[1]
            if (!relation.startsWith("http")) {
                relation = "http://ex.com/" + relation
            }
            var tail = current[2]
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
