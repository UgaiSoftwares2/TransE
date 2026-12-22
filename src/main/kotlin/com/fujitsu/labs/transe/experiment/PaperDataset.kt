package com.fujitsu.labs.transe.experiment

import com.fujitsu.labs.transe.Embedding
import com.fujitsu.labs.transe.LoadRDF
import java.io.File
import kotlin.random.Random

internal data class PaperDataset(
    val name: String,
    val train: List<Triple<String, String, String>>,
    val valid: List<Triple<String, String, String>>,
    val test: List<Triple<String, String, String>>,
    val includePropertiesAsEntities: Boolean,
) {
    val known = if (train === test) train else train + valid + test
    val relations = known.map { it.third }.distinct().sorted()
    val graphEntities = known.asSequence().flatMap { sequenceOf(it.first, it.second) }.distinct().sorted().toList()
    val propertyEndpointTriples =
        relations.toHashSet().let { properties -> known.count { it.first in properties || it.second in properties } }
    val entities = if (includePropertiesAsEntities) (graphEntities + relations).distinct().sorted() else graphEntities

    init {
        require(train.isNotEmpty() && test.isNotEmpty()) { "$name must have training and test triples" }
    }

    fun index(
        model: Embedding,
        triples: List<Triple<String, String, String>>,
    ): List<IndexedTriple> =
        triples.map { (h, t, r) ->
            IndexedTriple(model.entity2id.getValue(h), model.relation2id.getValue(r), model.entity2id.getValue(t))
        }

    companion object {
        fun fb15k(directory: File): PaperDataset {
            fun read(split: String): List<Triple<String, String, String>> {
                val shortName = directory.resolve("$split.txt")
                val file = if (shortName.isFile) shortName else directory.resolve("freebase_mtr100_mte100-$split.txt")
                require(file.isFile) { "Missing FB15K split: ${file.path}" }
                return file.useLines { lines ->
                    lines.mapIndexed { index, line ->
                        val fields = line.split('\t')
                        require(fields.size == 3 && fields.all { it.isNotBlank() }) { "Invalid triple in ${file.path}:${index + 1}" }
                        // FB15K files use head, relation, tail; Embedding.prepare uses head, tail, relation.
                        Triple(fields[0], fields[2], fields[1])
                    }.toList()
                }
            }
            return PaperDataset("FB15K", read("train"), read("valid"), read("test"), false)
        }

        fun speckled(
            file: File,
            trainRatio: Double? = null,
            splitSeed: Long = 0,
        ): PaperDataset {
            require(trainRatio == null || (trainRatio > 0.0 && trainRatio < 1.0)) { "Training ratio must be between zero and one" }
            require(file.isFile) { "Missing SpeckledBand RDF: ${file.path}" }
            val rdf = LoadRDF(file.path)
            val triples =
                try {
                    rdf.triples.sortedWith(compareBy({ it.first }, { it.third }, { it.second }))
                } finally {
                    rdf.model.close()
                }
            if (trainRatio == null) return PaperDataset("SpeckledBand", triples, emptyList(), triples, true)
            val trainCount = (triples.size * trainRatio).toInt()
            require(trainCount in 1 until triples.size) { "The split must contain training and test triples" }
            val shuffled = triples.shuffled(Random(splitSeed))
            return PaperDataset("SpeckledBand", shuffled.take(trainCount), emptyList(), shuffled.drop(trainCount), true)
        }
    }
}
