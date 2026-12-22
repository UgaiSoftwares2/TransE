package com.fujitsu.labs.transe

import java.io.IOException

/**
 * TransU (TransR): predicates and entities with the same identifier share a vector.
 * Each predicate retains its own TransR projection matrix.
 * https://arxiv.org/abs/2504.02889
 */
class TransUTransR : TransR {
    constructor(fileName: String) : super(fileName)
    constructor() : super()

    init {
        require(relationDimension == n) { "TransU requires equal entity and relation dimensions" }
    }

    override val vectorFormat: String = "TransU:1"

    override fun prepare(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): TransUTransR {
        super.prepare(entities.distinct(), relations.distinct(), triples)
        return this
    }

    override fun initializeTrainingEntities(): Array<DoubleArray> = shareTrainingVectors(entityVec, relationVec, entity2id, id2relation)

    override fun validateLoadedVectors(
        entities: Array<DoubleArray>,
        relations: Array<DoubleArray>,
        entityIds: Map<Int, String>,
        relationIds: Map<Int, String>,
    ) {
        restoreSharedVectors(entities, relations, entityIds, relationIds)
        val dimension = entities.firstOrNull()?.size ?: relations.firstOrNull()?.size ?: n
        if (entities.any { it.size != dimension } || relations.any { it.size != dimension }) {
            throw IOException("TransU entity and relation dimensions must match")
        }
    }
}
