package com.fujitsu.labs.transe.server

import com.fasterxml.jackson.databind.ObjectMapper
import javax.inject.Singleton
import com.fujitsu.labs.transe.LoadRDF
import com.fujitsu.labs.transe.Embedding
import com.fujitsu.labs.transe.TransE
import com.fujitsu.labs.transe.LoadQuery
import com.fujitsu.labs.transe.ExtendedModel
import io.swagger.v3.oas.annotations.Operation
import mu.KotlinLogging
import org.apache.jena.query.QueryExecutionFactory
import org.apache.jena.query.QueryFactory
import org.apache.jena.query.ResultSetFormatter
import java.io.ByteArrayOutputStream
import java.util.Properties
import javax.ws.rs.GET
import javax.ws.rs.POST
import javax.ws.rs.Path
import javax.ws.rs.QueryParam
import javax.ws.rs.DefaultValue
import javax.ws.rs.Produces
import javax.ws.rs.Consumes
import javax.ws.rs.core.MediaType

/**
 *
 * @author ugai
 */
@Path("/")
@Produces("application/json")
@Singleton
class QueryServer {
    private val logger = KotlinLogging.logger {}
    val rdf: LoadRDF
    val transE: Embedding

    init {
        val property = Properties()
        property.load(this.javaClass.classLoader.getResource("server.properties").openStream())
        val rdfFile = property.getProperty("rdfFile")
        rdf = LoadRDF(rdfFile, property.getProperty("lang"))
        transE = TransE(this.javaClass.classLoader.getResource("params.properties").path)
        transE.prepare(rdf.entities, rdf.relations, rdf.triples).run()
        logger.info("Loading RDF File")
    }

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

    private fun makeTripleList(query: List<List<String>>): List<Triple<String, String, String>> {
        val list: MutableList<Triple<String, String, String>> = mutableListOf()
        query.forEach {
            list.add(Triple(it[0], it[1], it[2]))
        }
        return list
    }
}