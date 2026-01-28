package com.fujitsu.labs.transe

import io.github.oshai.kotlinlogging.KotlinLogging
import org.apache.jena.rdf.model.Model
import org.apache.jena.rdf.model.ModelFactory

class LoadRDF(
    private val fileName: String,
    private val lang: String = "TURTLE",
) : RDFModel {
    private val logger = KotlinLogging.logger {}

    /**
     * リレーションのリストを得る.
     */
    override val relations: List<String>

    /**
     * エンティティのリストを得る.
     */
    override val entities: List<String>

    /**
     * 3つ組のリストを得る.
     */
    override val triples: MutableList<Triple<String, String, String>> = mutableListOf()
    override val model: Model = ModelFactory.createDefaultModel()

    init {
        val relationList: MutableList<String> = mutableListOf()
        val entityList: MutableList<String> = mutableListOf()
        model.read(fileName, lang)
        model.listStatements().forEach {
            entityList.add(it.subject.toString())
            relationList.add(it.predicate.toString())
            entityList.add(it.getObject().toString())
            triples.add(Triple(it.subject.toString(), it.getObject().toString(), it.predicate.toString()))
        }
        relations = relationList.distinct()
        entities = entityList.distinct()
    }
}
