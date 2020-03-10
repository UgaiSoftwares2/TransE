package com.fujitsu.labs.transe.reaction

import com.fasterxml.jackson.annotation.JsonInclude
import com.fasterxml.jackson.databind.ObjectMapper
import com.fujitsu.labs.transe.Embedding
import com.fujitsu.labs.transe.LoadRDF
import com.fujitsu.labs.transe.TransE
import com.fujitsu.labs.transe.reaction.Cluster
import com.fujitsu.labs.transe.reaction.Person
import com.fujitsu.labs.transe.reaction.Predict
import mu.KotlinLogging
import org.apache.commons.cli.DefaultParser
import org.apache.commons.cli.HelpFormatter
import org.apache.commons.cli.Options
import org.apache.jena.query.QueryExecutionFactory
import org.apache.jena.rdf.model.Model
import kotlin.system.exitProcess

private val logger = KotlinLogging.logger {}

class ReactionQueries(private val model: Model) {

    fun getProfile(id: String): Map<String, String> {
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

    fun getReaction(id: String): Map<String, String> {
        val queryString = """
            PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
            prefix patient: <http://pavo.ling.flab.fujitsu.co.jp/Reaction/>
            prefix pont: <http://pavo.ling.flab.fujitsu.co.jp/Reaction/ontology/>
            prefix ont: <http://pavo.ling.flab.fujitsu.co.jp/Reaction/Ontology/>
            prefix reaction: <http://pavo.ling.flab.fujitsu.co.jp/Reaction/Reaction/>
            prefix drug: <http://pavo.ling.flab.fujitsu.co.jp/Reaction/GivenDrug/>
            SELECT ?reaction ?tenki ?disease ?rid
            WHERE {
             ?rid ont:case patient:$id .
             ?rid ont:reaction ?o .
             ?o rdfs:label ?reaction .
             OPTIONAL {
              ?rid ont:tenki ?o2 .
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
            profile[it] =
            when {
                pData.get(it).isLiteral -> pData.getLiteral(it).string
                pData.get(it).isResource -> pData.getResource(it).uri
                else -> ""
            }
        }
        return profile
    }

    fun getDrugs(id: String): List<String> {
        val queryString = """
            PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
            prefix patient: <http://pavo.ling.flab.fujitsu.co.jp/Reaction/>
            prefix pont: <http://pavo.ling.flab.fujitsu.co.jp/Reaction/ontology/>
            prefix ont: <http://pavo.ling.flab.fujitsu.co.jp/Reaction/Ontology/>
            prefix reaction: <http://pavo.ling.flab.fujitsu.co.jp/Reaction/Reaction/>
            prefix drug: <http://pavo.ling.flab.fujitsu.co.jp/Reaction/GivenDrug/>
            SELECT ?drug
            WHERE {
             ?ddrug ont:case patient:$id .
             ?ddrug ont:drug ?drug0 .
             ?drug0 rdfs:label ?drug .
            } 
       """.trimIndent()
        val resultSet = QueryExecutionFactory.create(queryString, model).execSelect()
        val drugList: MutableList<String> = mutableListOf()
        logger.info("End getDrugs Query Execution...")
        resultSet.forEach {
            drugList.add(it.getLiteral("drug").string)
        }
        return drugList
    }

    fun getPatients(id: String): List<String> {
        val queryString = """
            PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
            prefix patient: <http://pavo.ling.flab.fujitsu.co.jp/Reaction/>
            prefix pont: <http://pavo.ling.flab.fujitsu.co.jp/Reaction/ontology/>
            prefix ont: <http://pavo.ling.flab.fujitsu.co.jp/Reaction/Ontology/>
            prefix reaction: <http://pavo.ling.flab.fujitsu.co.jp/Reaction/Reaction/>
            prefix drug: <http://pavo.ling.flab.fujitsu.co.jp/Reaction/GivenDrug/>
            SELECT ?patient
            WHERE {
             ?drug ont:case patient:$id .
             ?drug ont:reaction ?o .
             ?drug2 ont:reaction ?o .
             ?drug2 ont:case ?patient0 .
#             ?hist ont:case patient:$id .
#             ?hist a ont:History .
#             ?hist ont:disease ?disease .
#             ?hist1 ont:disease ?disease .
#             ?hist1 ont:case ?patient0 .
             ?patient0  pont:Identity ?patient .
            } 
       """.trimIndent()
        val resultSet = QueryExecutionFactory.create(queryString, model).execSelect()
        val drugList: MutableList<String> = mutableListOf()
        logger.info("End getPatients Query Execution...")
        resultSet.forEach {
            drugList.add(it.getLiteral("patient").string)
        }
        return drugList
    }

}
