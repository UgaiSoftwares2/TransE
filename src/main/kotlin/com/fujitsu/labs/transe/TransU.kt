package com.fujitsu.labs.transe

/**
 * TransU (TransE): subjects, objects and predicates share one embedding per identifier.
 * https://arxiv.org/abs/2504.02889
 */
class TransU : TransE {
    constructor(fileName: String) : super(fileName)
    constructor() : super()

    private var unifiedVectors: Array<DoubleArray> = emptyArray()

    override val trainingEntityVec: Array<DoubleArray>
        get() = unifiedVectors

    override fun prepare(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): TransU {
        super.prepare(entities.distinct(), relations.distinct(), triples)
        return this
    }

    // Ensure small ontology graphs are trainable with the default batch count.
    override fun samplesPerEpoch(): Int = if (fbH.size < nbatches) fbH.size else super.samplesPerEpoch()

    override fun initializeVectors() {
        entityVec = Array(entityNum) { randomVector() }
        relationVec = Array(relationNum) { index ->
            entity2id[id2relation.getValue(index)]?.let { entityVec[it] } ?: randomVector()
        }
        // Predicate-only identifiers also participate in negative sampling.
        // Prediction retains the original subject/object and predicate candidate sets.
        unifiedVectors = entityVec + relationVec.filterIndexed { index, _ ->
            id2relation.getValue(index) !in entity2id
        }
    }
}
