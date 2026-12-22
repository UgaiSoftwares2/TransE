package com.fujitsu.labs.transe.server

import com.fujitsu.labs.transe.Embedding
import com.fujitsu.labs.transe.ExtendedModel
import com.fujitsu.labs.transe.LoadQuery
import com.fujitsu.labs.transe.LoadRDF
import io.swagger.v3.oas.annotations.Operation
import jakarta.inject.Singleton
import jakarta.ws.rs.BadRequestException
import jakarta.ws.rs.Consumes
import jakarta.ws.rs.POST
import jakarta.ws.rs.Path
import jakarta.ws.rs.Produces
import jakarta.ws.rs.core.MediaType
import mu.KotlinLogging
import org.apache.jena.query.QueryExecutionFactory
import org.apache.jena.query.QueryFactory
import org.apache.jena.query.ResultSetFormatter
import tools.jackson.databind.ObjectMapper
import java.io.ByteArrayOutputStream

/**
 * Defines a RESTful service for querying RDF data using a SPARQL-like API.
 * This service allows for the execution of queries against RDF data and returns results in JSON format.
 *
 * @property rdf The RDF data loader.
 * @property transE The embedding model used for enhancing query capabilities.
 * @author ugai
 */
@Path("/")
@Produces("application/json")
@Singleton
class QueryServer {
    private val logger = KotlinLogging.logger {}
    val rdf: LoadRDF = Predictor.rdf
    val transE: Embedding = Predictor.transE

    /**
     * Receives a JSON payload representing a list of triples, processes the query,
     * and returns the result set in JSON format.
     * Additionally, it computes and includes scores for the results based on the transE model.
     *
     * @param queryTriple A list of lists, where each inner list represents a triple
     * in the format [subject, predicate, object].
     * @return A JSON string containing the query result set and scores.
     */
    @Operation(
        summary = "Query API",
        description = "SPARQL Like Query API",
    )
    @Path("/query")
    @POST
    @Consumes(MediaType.APPLICATION_JSON)
    @Produces(MediaType.APPLICATION_JSON)
    @JvmSuppressWildcards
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
        ByteArrayOutputStream().use { st ->
            ResultSetFormatter.outputAsJSON(st, resultSet)
            val json = ObjectMapper().writeValueAsString(extendedModel.predictMap)
            return "{ \"resultset\": ${st.toString("UTF-8")}, \"score\": $json }"
        }
    }

    /**
     * Converts a list of lists representing triples into a list of Triple objects.
     *
     * @param query A list of lists, where each inner list represents a triple in the format [subject, predicate, object].
     * @return A list of Triple objects.
     */
    private fun makeTripleList(query: List<List<String>>): List<Triple<String, String, String>> =
        query.map {
            if (it.size != 3) throw BadRequestException("Each query row must contain exactly three elements")
            Triple(it[0], it[1], it[2])
        }
}
