package com.fujitsu.labs.transe

import org.apache.jena.rdf.model.Model
import org.apache.jena.rdf.model.RDFNode
import org.apache.jena.riot.out.NodeFmtLib

/** Preserve existing identifiers unless distinct RDF nodes have the same display string. */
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
    val groups = nodes.groupBy { it.toString() }
    val reserved = groups.keys.toMutableSet()
    val identifiers = mutableMapOf<RDFNode, String>()
    for ((display, group) in groups) {
        if (group.size == 1) {
            identifiers[group.single()] = display
            continue
        }
        for (node in group.sortedBy { NodeFmtLib.strNT(it.asNode()) }) {
            if (node.isURIResource) {
                identifiers[node] = display
            } else {
                var identifier = NodeFmtLib.strNT(node.asNode())
                while (!reserved.add(identifier)) identifier = "_$identifier"
                identifiers[node] = identifier
            }
        }
    }
    return identifiers
}
