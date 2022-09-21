package com.fujitsu.labs.transe

import org.apache.jena.rdf.model.Model

interface RDFModel {
    val model: Model
    val entities: List<String>
    val relations: List<String>
    val triples: List<Triple<String, String, String>>
}
