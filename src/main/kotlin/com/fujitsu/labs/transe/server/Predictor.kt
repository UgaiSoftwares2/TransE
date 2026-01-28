package com.fujitsu.labs.transe.server

import com.fujitsu.labs.transe.Embedding
import com.fujitsu.labs.transe.LoadRDF
import com.fujitsu.labs.transe.TransE
import io.github.oshai.kotlinlogging.KotlinLogging
import java.io.File
import java.util.Properties

object Predictor {
    private val logger = KotlinLogging.logger {}
    val rdf: LoadRDF
    val transE: Embedding

    init {
        val property = Properties()
        property.load(
            this.javaClass.classLoader
                .getResource("server.properties")
                .openStream(),
        )
        val rdfFile = property.getProperty("rdfFile")
        rdf = LoadRDF(rdfFile, property.getProperty("lang"))
        val vectorFile = property.getProperty("vectorFile")
        transE =
            TransE(
                this.javaClass.classLoader
                    .getResource("params.properties")
                    .path,
            )
        val vFile = File(vectorFile)
        if (vFile.exists()) {
            transE.loadVectors(vectorFile)
        } else {
            transE.prepare(rdf.entities, rdf.relations, rdf.triples).run()
        }
        logger.info { "Loading RDF File in Predictor" }
    }
}
