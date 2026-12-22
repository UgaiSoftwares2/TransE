package com.fujitsu.labs.transe.server

import com.fujitsu.labs.transe.Embedding
import com.fujitsu.labs.transe.LoadRDF
import com.fujitsu.labs.transe.TransE
import com.fujitsu.labs.transe.validateRdfModel
import mu.KotlinLogging
import java.io.File
import java.util.Properties

/**
 * Singleton object responsible for initializing and providing access to the RDF data loader
 * and the embedding model.
 *
 * This object loads configuration from properties files, initializes the RDF data loader
 * with the specified RDF file and language,
 * and prepares the TransE embedding model either by loading precomputed vectors
 * or by generating new ones based on the RDF data.
 */
object Predictor {
    private val logger = KotlinLogging.logger {}

    /**
     * The RDF data loader, initialized with data from the specified RDF file.
     */
    val rdf: LoadRDF

    /**
     * The TransE embedding model, used for generating embeddings for entities and relations in the RDF data.
     */
    val transE: Embedding

    init {
        // Load server properties
        val property = Properties()
        property.load(this.javaClass.classLoader.getResource("server.properties").openStream())

        // Initialize RDF loader
        val rdfFile = property.getProperty("rdfFile")
        rdf = LoadRDF(rdfFile, property.getProperty("lang"))

        // Initialize TransE model
        val vectorFile = property.getProperty("vectorFile")
        transE = TransE(this.javaClass.classLoader.getResource("params.properties").path)

        // Load or prepare vectors for the TransE model
        val vFile = File(vectorFile)
        if (vFile.exists()) {
            transE.loadVectors(vectorFile)
            validateRdfModel(transE, rdf)
        } else {
            transE.prepare(rdf.entities, rdf.relations, rdf.triples).run()
        }
        logger.info("Loading RDF File in Predictor")
    }
}
