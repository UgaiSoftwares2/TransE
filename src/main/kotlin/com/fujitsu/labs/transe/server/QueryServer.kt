package com.fujitsu.labs.transe.server

import com.fasterxml.jackson.databind.ObjectMapper
import com.fujitsu.labs.transe.*
import com.fujitsu.labs.transe.reaction.Cluster
import com.fujitsu.labs.transe.reaction.Person
import com.fujitsu.labs.transe.reaction.Predict
import com.fujitsu.labs.transe.reaction.ReactionQueries
import io.swagger.v3.oas.annotations.Operation
import java.io.ByteArrayOutputStream
import javax.inject.Singleton
import javax.ws.rs.core.MediaType
import mu.KotlinLogging
import org.apache.jena.query.QueryExecutionFactory
import org.apache.jena.query.QueryFactory
import org.apache.jena.query.ResultSetFormatter
import javax.ws.rs.*

/**
 *
 * @author ugai
 */
@Path("/")
@Produces("application/json")
@Singleton
class QueryServer {
    private val logger = KotlinLogging.logger {}
    val rdf: LoadRDF = Predictor.rdf
    val transE: TransE = Predictor.transE

    @Operation(summary = "Query API",
            description = "SPARQL Like Query API")
    @Path("/query")
    @POST
    @Consumes(MediaType.APPLICATION_JSON)
    @Produces(MediaType.APPLICATION_JSON)
    fun postDiseases(queryTriple: List<List<String>>): String {
        logger.info("Query CSV Loading...")
        val queryObject = LoadQuery(makeTripleList(queryTriple))
        val exps = queryObject.exps
        logger.debug(exps.toString())
        logger.debug(queryObject.getQueryString())
        val extendedModel = ExtendedModel(transE, rdf.model, exps)
        val query = QueryFactory.create(queryObject.getQueryString())
        logger.info("Start Query Execution...")
        val resultSet = QueryExecutionFactory.create(query, extendedModel.model).execSelect()
        logger.info("End Query Execution...")
        val st = ByteArrayOutputStream()
        ResultSetFormatter.outputAsJSON(st, resultSet)
        st.close()
        val mapper = ObjectMapper()
        val json = mapper.writeValueAsString(extendedModel.predictMap)
        return "{ \"resultset\": ${st.toString("UTF-8")}, \"score\": $json }"
    }

    val cache : MutableMap<String, Predict> = mutableMapOf()

    @Operation(summary = "API for Prediction of Reaction",
            description = "API for Prediction of Reaction")
    @Path("/reaction/{id}")
    @GET
    @Produces(MediaType.APPLICATION_JSON)
    fun getReaction(@PathParam("id") id: String): Predict {
        var predict = cache[id]
        if(predict != null) return predict
        val ex = ReactionQueries(rdf.model)
        predict = Predict(id)
        cache[id] = predict
        predict.profile = ex.getProfile(id)
        val reaction = ex.getReaction(id)
        predict.disease = reaction["disease"]
        predict.reaction = reaction["reaction"]
        predict.tenki = reaction["tenki"]
        predict.drugs = ex.getDrugs(id)
        val patients = ex.getPatients(id)
        val patientsList : MutableList<Person> = mutableListOf()
        logger.info("Vector Loading...")
        predict.pTenki = transE.predictTail00n(reaction["rid"]!!, "http://pavo.ling.flab.fujitsu.co.jp/Reaction/Ontology/tenki", 5).map {
                 it.key.replace("http://pavo.ling.flab.fujitsu.co.jp/Reaction/Reaction/","") to it.value
        }.toMap()
        predict.pReaction = transE.predictTail00n(reaction["rid"]!!, "http://pavo.ling.flab.fujitsu.co.jp/Reaction/Ontology/reaction", 5).map {
                 it.key.replace("http://pavo.ling.flab.fujitsu.co.jp/Reaction/Reaction/","") to it.value
        }.toMap()
        val cluster = Cluster(patients, transE)
        cluster.cluster().forEach {
            patientsList.add(Person(ex.getProfile(it), ex.getDrugs(it)))
        }
        predict.cluster = patientsList
        predict.group = cluster.predict(id)
        return predict
    }


    private fun makeTripleList(query: List<List<String>>): List<Triple<String, String, String>> {
        val list: MutableList<Triple<String, String, String>> = mutableListOf()
        query.forEach {
            list.add(Triple(it[0].trim(), it[1].trim(), it[2].trim()))
        }
        return list
    }
}
