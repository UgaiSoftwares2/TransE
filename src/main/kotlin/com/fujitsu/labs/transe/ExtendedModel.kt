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
        expList.zip(predictions).forEach { (exp, prediction) ->
            if (exp.varLocation.equals("tail")) {
                val head = fixURI(exp.head)
                val relation = fixURI(exp.relation)
                prediction.forEach {
                    val tail = fixURI(it.key)
                    model.createResource(head).addProperty(model.createProperty(relation), model.createResource(tail))
                }
            } else if (exp.varLocation.equals("head")) {
                val tail = fixURI(exp.tail)
                val relation = fixURI(exp.relation)
                prediction.forEach {
                    val head = fixURI(it.key)
                    model.createResource(head).addProperty(model.createProperty(relation), model.createResource(tail))
                }
            } else if (exp.varLocation.equals("relation")) {
                val head = fixURI(exp.head)
                val tail = fixURI(exp.tail)
                prediction.forEach {
                    val relation = fixURI(it.key)
                    model.createResource(head).addProperty(model.createProperty(relation), model.createResource(tail))
                }
            }
        }
    }

    private fun fixURI(str: String): String {
        return str
    }
}
