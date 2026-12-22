package com.fujitsu.labs.transe

import java.io.EOFException
import java.io.IOException
import java.io.ObjectInputStream
import java.io.ObjectOutputStream

/**
 * TransU (ComplEx): entities and predicates with the same identifier share
 * both the real and imaginary components of their embedding.
 * https://arxiv.org/abs/2504.02889
 */
class TransUComplEx : ComplEx {
    constructor(fileName: String) : super(fileName)
    constructor() : super()

    override fun prepare(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): TransUComplEx {
        super.prepare(entities.distinct(), relations.distinct(), triples)
        return this
    }

    override fun samplesPerEpoch(): Int = fbH.size

    override fun initializeTrainingEntities(): Array<DoubleArray> = shareTrainingVectors(entityVec, relationVec, entity2id, id2relation)

    override fun validateLoadedVectors(
        entities: Array<DoubleArray>,
        relations: Array<DoubleArray>,
        entityIds: Map<Int, String>,
        relationIds: Map<Int, String>,
    ) {
        super.validateLoadedVectors(entities, relations, entityIds, relationIds)
        restoreSharedVectors(entities, relations, entityIds, relationIds)
    }

    override fun writeModelData(output: ObjectOutputStream) {
        output.writeObject(VECTOR_FORMAT)
    }

    override fun readModelData(
        input: ObjectInputStream,
        entities: Array<DoubleArray>,
        relations: Array<DoubleArray>,
    ) {
        val format =
            try {
                input.readObject()
            } catch (e: EOFException) {
                throw IOException("TransUComplEx vector format is missing", e)
            }
        if (format != VECTOR_FORMAT) {
            throw IOException("Unsupported TransUComplEx vector format: $format")
        }
    }

    private companion object {
        const val VECTOR_FORMAT = "TransUComplEx:1"
    }
}
