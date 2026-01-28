package com.fujitsu.labs.transe

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import io.github.oshai.kotlinlogging.KotlinLogging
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
        logger.debug { "Start Predictions..." }
        model = ModelFactory.createDefaultModel().add(model0)
        predictMap = mutableMapOf()
        runBlocking {
            expList.forEach { exp ->
                launch(Dispatchers.Default) {
                    logger.warn { "Start(${exp.valName})" }
                    val predict = transE.predict(exp.head, exp.relation, exp.tail, exp.varLocation, exp.score)
                    synchronized(predictMap) {
                        predictMap[exp.valName] = predict
                    }
                    logger.warn { "End(${exp.valName})" }
                }
            }
        }
        logger.debug { "End Predictions..." }
        expList.forEach { exp ->
            if (exp.varLocation.equals("tail")) {
                val head = fixURI(exp.head)
                val relation = fixURI(exp.relation)
                predictMap[exp.valName]!!.forEach {
                    val tail = fixURI(it.key)
                    model.createResource(head).addProperty(model.createProperty(relation), model.createResource(tail))
                }
            } else if (exp.varLocation.equals("head")) {
                val tail = fixURI(exp.tail)
                val relation = fixURI(exp.relation)
                predictMap[exp.valName]!!.forEach {
                    val head = fixURI(it.key)
                    model.createResource(head).addProperty(model.createProperty(relation), model.createResource(tail))
                }
            } else if (exp.varLocation.equals("relation")) {
                val head = fixURI(exp.head)
                val tail = fixURI(exp.tail)
                predictMap[exp.valName]!!.forEach {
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
