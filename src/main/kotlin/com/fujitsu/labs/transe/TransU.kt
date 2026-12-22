package com.fujitsu.labs.transe

import java.io.IOException
import java.io.ObjectInputStream
import java.io.ObjectOutputStream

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

    override fun initializeVectors() {
        super.initializeVectors()
        unifiedVectors = shareTrainingVectors(entityVec, relationVec, entity2id, id2relation)
    }

    override fun validateLoadedVectors(
        entities: Array<DoubleArray>,
        relations: Array<DoubleArray>,
        entityIds: Map<Int, String>,
        relationIds: Map<Int, String>,
    ) {
        restoreSharedVectors(entities, relations, entityIds, relationIds)
        val dimension = entities.firstOrNull()?.size ?: relations.firstOrNull()?.size ?: n
        if (entities.any { it.size != dimension } || relations.any { it.size != dimension }) {
            throw IOException("TransU vector dimensions must match")
        }
    }

    override fun writeModelData(output: ObjectOutputStream) {
        output.writeObject("TransUTransE:1")
    }

    override fun readModelData(
        input: ObjectInputStream,
        entities: Array<DoubleArray>,
        relations: Array<DoubleArray>,
    ) {
        if (input.readObject() != "TransUTransE:1") throw IOException("Unsupported TransU vector format")
    }
}
