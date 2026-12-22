package com.fujitsu.labs.transe

import java.io.EOFException
import java.io.IOException
import java.io.ObjectInputStream
import java.io.ObjectOutputStream
import kotlin.math.abs

/**
 * TransU with relation-specific TransH hyperplanes.
 * Entities and predicates with the same identifier share their translation vector.
 */
class TransUTransH : TransH {
    constructor(fileName: String) : super(fileName)
    constructor() : super()

    override val vectorFormat = "TransUTransH:3"

    override fun prepare(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): TransUTransH {
        super.prepare(entities, relations, triples)
        return this
    }

    override fun initializeTrainingEntities(): Array<DoubleArray> = shareTrainingVectors(entityVec, relationVec, entity2id, id2relation)

    override fun validateLoadedVectors(
        entities: Array<DoubleArray>,
        relations: Array<DoubleArray>,
        entityIds: Map<Int, String>,
        relationIds: Map<Int, String>,
    ) {
        val dimension = entities.firstOrNull()?.size ?: relations.firstOrNull()?.size ?: n
        if (dimension < 2 ||
            (entities.asSequence() + relations.asSequence()).any { it.size != dimension || it.any { value -> !value.isFinite() } }
        ) {
            throw IOException("Invalid TransUTransH embedding vectors")
        }
        restoreSharedVectors(entities, relations, entityIds, relationIds)
    }

    override fun writeModelData(output: ObjectOutputStream) {
        super.writeModelData(output)
        output.writeBoolean(useL1Distance)
    }

    override fun readModelData(
        input: ObjectInputStream,
        entities: Array<DoubleArray>,
        relations: Array<DoubleArray>,
    ) {
        try {
            val format = input.readObject()
            if (format != vectorFormat && format != "TransUTransH:1" && format != "TransUTransH:2") {
                throw IOException("Unsupported TransUTransH vector format: $format")
            }
            val loadedNormals = readNormals(input, entities, relations)
            if (format != vectorFormat &&
                loadedNormals.indices.any { r ->
                    val normal = loadedNormals[r]
                    abs(vecLen(normal) - 1.0) > 1e-8 || abs(normal.indices.sumOf { normal[it] * relations[r][it] }) > 1e-8
                }
            ) {
                throw IOException("Invalid TransUTransH hyperplane")
            }
            val legacyL1 = if (format == "TransUTransH:1") l1Flag else input.readBoolean()
            restoreHyperplanes(loadedNormals, legacyL1)
        } catch (e: EOFException) {
            throw IOException("TransUTransH hyperplane data is missing", e)
        }
    }
}
