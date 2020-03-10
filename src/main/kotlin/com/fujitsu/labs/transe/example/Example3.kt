package com.fujitsu.labs.transe.example

import com.fasterxml.jackson.annotation.JsonInclude
import com.fasterxml.jackson.databind.ObjectMapper
import com.fujitsu.labs.transe.Embedding
import com.fujitsu.labs.transe.LoadRDF
import com.fujitsu.labs.transe.TransE
import com.fujitsu.labs.transe.reaction.Cluster
import com.fujitsu.labs.transe.reaction.Person
import com.fujitsu.labs.transe.reaction.Predict
import com.fujitsu.labs.transe.reaction.ReactionQueries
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

    val ex = ReactionQueries(rdf.model)
    val predict = Predict(inputId)
    predict.profile = ex.getProfile(inputId)
    val reaction = ex.getReaction(inputId)
    predict.disease = reaction["disease"]
    predict.reaction = reaction["reaction"]
    predict.tenki = reaction["tenki"]
    predict.drugs = ex.getDrugs(inputId)
    val patients = ex.getPatients(inputId)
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
        patientsList.add(Person(ex.getProfile(it), ex.getDrugs(it)))
    }
    predict.cluster = patientsList
    predict.group = cluster.predict(inputId)
    val mapper = ObjectMapper()
    mapper.setSerializationInclusion(JsonInclude.Include.NON_NULL)
//    val json = mapper.writeValueAsString(predict)
    println(mapper.writerWithDefaultPrettyPrinter().writeValueAsString(predict))

}

class Example3() {
}
