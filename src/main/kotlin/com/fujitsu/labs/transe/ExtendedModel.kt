package com.fujitsu.labs.transe

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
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
     * 予測結果のマップ
     */
    val predictMap: Map<String, Map<String, Double>>

    init {
        logger.debug("Start Predictions...")
        model = ModelFactory.createDefaultModel().add(model0)
        predictMap = mutableMapOf()
        runBlocking {
            expList.forEach { exp ->
                launch(Dispatchers.Default) {
                    logger.warn("Start(${exp.valName})")
                    val predict = transE.predict(exp.head, exp.relation, exp.tail, exp.varLocation, exp.score)
                    synchronized(predictMap) {
                        predictMap[exp.valName] = predict
                    }
                    logger.warn("End(${exp.valName})")
                }
            }
        }
        logger.debug("End Predictions...")
        val nodes = rdfNodeIdentifiers(model0).entries.associate { it.value to it.key }
        expList.forEach { exp ->
            if (exp.varLocation !in setOf("head", "relation", "tail")) return@forEach
            predictMap.getValue(exp.valName).keys.forEach { candidate ->
                val head = if (exp.varLocation == "head") candidate else exp.head
                val relation = if (exp.varLocation == "relation") candidate else exp.relation
                val tail = if (exp.varLocation == "tail") candidate else exp.tail
                val subject = nodes[head] ?: model.createResource(head)
                val predicate = nodes[relation] ?: model.createProperty(relation)
                val obj = nodes[tail] ?: model.createResource(tail)
                if (subject.isResource && predicate.isURIResource) {
                    model.add(subject.asResource(), model.createProperty(predicate.asResource().uri), obj)
                }
            }
        }
    }
}
