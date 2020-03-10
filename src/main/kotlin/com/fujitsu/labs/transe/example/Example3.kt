package com.fujitsu.labs.transe.example

import com.fasterxml.jackson.annotation.JsonInclude
import com.fasterxml.jackson.databind.ObjectMapper
import com.fujitsu.labs.transe.Embedding
import com.fujitsu.labs.transe.LoadRDF
import com.fujitsu.labs.transe.TransE
import mu.KotlinLogging
import org.apache.commons.cli.DefaultParser
import org.apache.commons.cli.HelpFormatter
import org.apache.commons.cli.Options
import org.apache.jena.query.QueryExecutionFactory
import org.apache.jena.rdf.model.Model
import smile.clustering.KMeans
import smile.neighbor.KDTree
import kotlin.system.exitProcess

private val logger = KotlinLogging.logger {}

fun main(args: Array<String>) {
    val ex = Example3()
//    val inputId = "http://pavo.ling.flab.fujitsu.co.jp/Reaction/AB-04000603"
    val prefix = "http://pavo.ling.flab.fujitsu.co.jp/Reaction/"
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
    predict.drugs = ex.getDrugs(inputId, rdf.model)
    val patients = ex.getPatients(inputId, rdf.model)
    val patientsList : MutableList<Person> = mutableListOf()
    logger.info("Vector Loading...")
    val transE: TransE = TransE()
    transE.loadVectors(cmds[1])
    logger.info { "${reaction["rid"]!!}" }
//    predict.pTenki = transE.predictTail(reaction["rid"]!!, "http://pavo.ling.flab.fujitsu.co.jp/Reaction/Ontology/tenki", 0.8)
    predict.pTenki = transE.predictTail00n(reaction["rid"]!!, "http://pavo.ling.flab.fujitsu.co.jp/Reaction/Ontology/tenki", 5)
//    predict.pReaction = transE.predictTail(reaction["rid"]!!, "http://pavo.ling.flab.fujitsu.co.jp/Reaction/Ontology/reaction", 0.8)
    predict.pReaction = transE.predictTail00n(reaction["rid"]!!, "http://pavo.ling.flab.fujitsu.co.jp/Reaction/Ontology/reaction", 5)
    val cluster = Cluster(patients, transE)
    cluster.cluster().forEach {
        patientsList.add(Person(ex.getProfile(it, rdf.model), ex.getDrugs(it, rdf.model)))
    }
    predict.cluster = patientsList
    predict.group = cluster.predict(inputId)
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
        logger.info { "$queryString" }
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

    fun getDrugs(id: String, model: Model): List<String> {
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

    fun getPatients(id: String, model: Model): List<String> {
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
