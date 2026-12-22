package com.fujitsu.labs.transe

import mu.KotlinLogging
import org.apache.jena.rdf.model.Model
import org.apache.jena.rdf.model.ModelFactory

class LoadRDF(private val fileName: String, private val lang: String = "TURTLE") : RDFModel {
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
        org.apache.jena.riot.RDFParser.source(fileName)
            .lang(org.apache.jena.riot.RDFLanguages.nameToLang(lang))
            .labelToNode(org.apache.jena.riot.lang.LabelToNode.createIncremental())
            .parse(model)
        val identifiers = rdfNodeIdentifiers(model)
        model.listStatements().forEach {
            entityList.add(identifiers.getValue(it.subject))
            relationList.add(identifiers.getValue(it.predicate))
            entityList.add(identifiers.getValue(it.getObject()))
            triples.add(Triple(identifiers.getValue(it.subject), identifiers.getValue(it.getObject()), identifiers.getValue(it.predicate)))
        }
        relations = relationList.distinct()
        entities = entityList.distinct()
    }
}
