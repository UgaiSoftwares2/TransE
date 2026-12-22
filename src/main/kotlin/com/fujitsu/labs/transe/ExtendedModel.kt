package com.fujitsu.labs.transe

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.runBlocking
import mu.KotlinLogging
import org.apache.jena.rdf.model.Model
import org.apache.jena.rdf.model.ModelFactory

/**
 * 予測結果で拡張したRDFモデル.
 */
class ExtendedModel(private val transE: Embedding, private val model0: Model, private val expList: MutableList<Exp>) {
    private val logger = KotlinLogging.logger {}

    /**
     * 拡張されたモデル
     */
    val model: Model

    /**
     * Per-variable union of candidates across query rows, using the minimum score
     * for each candidate. SPARQL joins may eliminate candidates from the result set.
     */
    val predictMap: Map<String, Map<String, Double>>

    init {
        logger.debug("Start Predictions...")
        model = ModelFactory.createDefaultModel().add(model0)
        val predictions =
            runBlocking {
                expList.map { exp ->
                    async(Dispatchers.Default) {
                        transE.predict(exp.head, exp.relation, exp.tail, exp.varLocation, exp.score)
                    }
                }.awaitAll()
            }
        // Keep the public variable-level score map, combining candidates deterministically.
        predictMap =
            expList.indices.groupBy { expList[it].valName }.mapValues { (_, indices) ->
                indices.flatMap { predictions[it].entries }
                    .groupBy({ it.key }, { it.value })
                    .mapValues { (_, scores) -> scores.min() }
                    .toList().sortedBy { it.second }.toMap()
            }
        logger.debug("End Predictions...")
        val nodes = rdfNodeIdentifiers(model0).entries.associate { it.value to it.key }

        fun nodeFor(identifier: String): org.apache.jena.rdf.model.RDFNode =
            nodes[identifier] ?: if (identifier.startsWith("\"") || identifier.startsWith("_:")) {
                model.asRDFNode(org.apache.jena.sparql.util.NodeFactoryExtra.parseNode(identifier))
            } else {
                model.createResource(identifier)
            }
        expList.zip(predictions).forEach { (exp, prediction) ->
            if (exp.varLocation !in setOf("head", "relation", "tail")) return@forEach
            prediction.keys.forEach { candidate ->
                val head = if (exp.varLocation == "head") candidate else exp.head
                val relation = if (exp.varLocation == "relation") candidate else exp.relation
                val tail = if (exp.varLocation == "tail") candidate else exp.tail
                val subject = nodeFor(head)
                val predicate = nodeFor(relation)
                val obj = nodeFor(tail)
                if (subject.isResource && predicate.isURIResource) {
                    model.add(subject.asResource(), model.createProperty(predicate.asResource().uri), obj)
                }
            }
        }
    }
}
