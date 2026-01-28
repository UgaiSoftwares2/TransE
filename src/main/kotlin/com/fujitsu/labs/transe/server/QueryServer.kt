package com.fujitsu.labs.transe.server

import com.fasterxml.jackson.databind.ObjectMapper
import com.fujitsu.labs.transe.Embedding
import com.fujitsu.labs.transe.ExtendedModel
import com.fujitsu.labs.transe.LoadQuery
import com.fujitsu.labs.transe.LoadRDF
import io.swagger.v3.oas.annotations.Operation
import jakarta.inject.Singleton
import jakarta.ws.rs.Consumes
import jakarta.ws.rs.POST
import jakarta.ws.rs.Path
import jakarta.ws.rs.Produces
import jakarta.ws.rs.core.MediaType
import io.github.oshai.kotlinlogging.KotlinLogging
import org.apache.jena.query.QueryExecutionFactory
import org.apache.jena.query.QueryFactory
import org.apache.jena.query.ResultSetFormatter
import java.io.ByteArrayOutputStream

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
    val transE: Embedding = Predictor.transE

    @Operation(
        summary = "Query API",
        description = "SPARQL Like Query API",
    )
    @Path("/query")
    @POST
    @Consumes(MediaType.APPLICATION_JSON)
    @Produces(MediaType.APPLICATION_JSON)
    fun postDiseases(queryTriple: List<List<String>>): String {
        logger.info { "Query CSV Loading..." }
        val queryObject = LoadQuery(makeTripleList(queryTriple))
        val exps = queryObject.exps
        logger.debug { exps.toString() }
        logger.debug { queryObject.getQueryString() }
        val extendedModel = ExtendedModel(transE, rdf.model, exps)
        val query = QueryFactory.create(queryObject.getQueryString())
        logger.info { "Start Query Execution..." }
        val resultSet = QueryExecutionFactory.create(query, extendedModel.model).execSelect()
        logger.info { "End Query Execution..." }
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
            list.add(Triple(it[0].trim(), it[1].trim(), it[2].trim()))
        }
        return list
    }
}
