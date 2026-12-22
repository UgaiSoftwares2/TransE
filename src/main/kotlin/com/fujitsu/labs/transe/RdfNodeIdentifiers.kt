package com.fujitsu.labs.transe

import org.apache.jena.rdf.model.Model
import org.apache.jena.rdf.model.RDFNode
import org.apache.jena.riot.out.NodeFmtLib

/** URI identifiers are preserved; non-URI nodes use their typed N-Triples form. */
internal fun rdfNodeIdentifiers(model: Model): Map<RDFNode, String> {
    val nodes = mutableSetOf<RDFNode>()
    val statements = model.listStatements()
    try {
        statements.forEach { statement ->
            nodes.addAll(listOf(statement.subject, statement.predicate, statement.getObject()))
        }
    } finally {
        statements.close()
    }
    return nodes.associateWith { if (it.isURIResource) it.asResource().uri else NodeFmtLib.strNT(it.asNode()) }
}

internal fun validateRdfModel(
    embedding: Embedding,
    rdf: LoadRDF,
) {
    val nonUriIdentifiers = rdfNodeIdentifiers(rdf.model).filterKeys { !it.isURIResource }.values
    require(nonUriIdentifiers.all { it in embedding.entity2id }) {
        "Saved RDF model identifiers do not match the graph. Retrain using the current RDF loader."
    }
}
