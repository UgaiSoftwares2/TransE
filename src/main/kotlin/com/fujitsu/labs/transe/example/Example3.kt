package com.fujitsu.labs.transe.example

import com.fasterxml.jackson.annotation.JsonInclude
import com.fasterxml.jackson.databind.ObjectMapper
import com.fujitsu.labs.transe.LoadRDF
import mu.KotlinLogging
import org.apache.commons.cli.DefaultParser
import org.apache.commons.cli.HelpFormatter
import org.apache.commons.cli.Options
import org.apache.jena.query.QueryExecutionFactory
import org.apache.jena.rdf.model.Model
import kotlin.system.exitProcess

private val logger = KotlinLogging.logger {}

fun main(args: Array<String>) {
    val ex = Example3()
//    val inputId = "http://pavo.ling.flab.fujitsu.co.jp/Reaction/AB-04000603"
    val inputId = "AB-04000014"
    val options = Options().apply {
        addOption("h", false, "display this help")
        addOption("r", true, "format of RDF (default: TURTLE) TURTLE, N-TRIPLES, N3, RDF/XML")
    }
    val cmd = DefaultParser().parse(options, args)
    if (cmd.hasOption("h")) {
        val formatter = HelpFormatter()
        formatter.printHelp("TransE [OPTIONS] rdf.ttl rdf.bin query.sparql", options)
        exitProcess(0)
    }
    val cmds = cmd.args
    logger.info("Start RDF Graph Loading... ${cmds[0]}")
    val rdf =
            if (cmd.hasOption("r")) {
                LoadRDF(cmds[0], cmd.getOptionValue("r"))
            } else {
                LoadRDF(cmds[0])
            }

    val predict = Predict(inputId)
    predict.profile = ex.getProfile(inputId, rdf.model)
    val reaction = ex.getReaction(inputId, rdf.model)
    predict.disease = reaction["disease"]
    predict.reaction = reaction["reaction"]
    predict.tenki = reaction["tenki"]
    val mapper = ObjectMapper()
    mapper.setSerializationInclusion(JsonInclude.Include.NON_NULL)
//    val json = mapper.writeValueAsString(predict)
    println(mapper.writerWithDefaultPrettyPrinter().writeValueAsString(predict))

}

class Example3 {

    fun getProfile(id: String, model: Model): Map<String, String> {
        val queryString = """
            prefix patient: <http://pavo.ling.flab.fujitsu.co.jp/Reaction/>
            prefix pont: <http://pavo.ling.flab.fujitsu.co.jp/Reaction/ontology/>
            prefix ont: <http://pavo.ling.flab.fujitsu.co.jp/Reaction/Ontology/>
            prefix reaction: <http://pavo.ling.flab.fujitsu.co.jp/Reaction/Reaction/>
            prefix drug: <http://pavo.ling.flab.fujitsu.co.jp/Reaction/GivenDrug/>
            SELECT * 
            WHERE {
             patient:$id  pont:Identity ?id .
             OPTIONAL {
                patient:$id  pont:Height ?height .
             }
             OPTIONAL {
                patient:$id  pont:Age ?age .
              }
             OPTIONAL {
                patient:$id  pont:Gender ?gender .
              }
             OPTIONAL {
                patient:$id pont:Weight ?weight .
              }
            }
        """.trimIndent()
        val resultSet = QueryExecutionFactory.create(queryString, model).execSelect()
        val profile: MutableMap<String, String> = mutableMapOf()
        logger.info("End getProfile Query Execution...")
        val pData = resultSet.next()
        pData.varNames().forEach {
            profile[it] = pData.getLiteral(it).string
        }
        return profile
    }

    fun getReaction(id: String, model: Model): Map<String, String> {
        val queryString = """
            PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
            prefix patient: <http://pavo.ling.flab.fujitsu.co.jp/Reaction/>
            prefix pont: <http://pavo.ling.flab.fujitsu.co.jp/Reaction/ontology/>
            prefix ont: <http://pavo.ling.flab.fujitsu.co.jp/Reaction/Ontology/>
            prefix reaction: <http://pavo.ling.flab.fujitsu.co.jp/Reaction/Reaction/>
            prefix drug: <http://pavo.ling.flab.fujitsu.co.jp/Reaction/GivenDrug/>
            SELECT ?reaction ?tenki ?disease
            WHERE {
             ?drug ont:case patient:$id .
             ?drug ont:reaction ?o .
             ?o rdfs:label ?reaction .
             OPTIONAL {
              ?drug ont:tenki ?o2 .
              ?o2 rdfs:label ?tenki .
             }
             OPTIONAL {
             ?hist ont:case patient:$id .
             ?hist a ont:History .
             ?hist ont:disease ?disease .
             }
            } 
        """.trimIndent()
        val resultSet = QueryExecutionFactory.create(queryString, model).execSelect()
        val profile: MutableMap<String, String> = mutableMapOf()
        logger.info("End getProfile Query Execution...")
        val pData = resultSet.next()
        pData.varNames().forEach {
            profile[it] = pData.getLiteral(it).string
        }
        return profile
    }
}