package com.fujitsu.labs.transe

import java.io.IOException

// Predicate-only identifiers participate in negative sampling, while predictions
// retain the original entity and relation candidate sets.
internal fun shareTrainingVectors(
    entities: Array<DoubleArray>,
    relations: Array<DoubleArray>,
    entityIds: Map<String, Int>,
    relationIds: Map<Int, String>,
): Array<DoubleArray> {
    for ((id, name) in relationIds) {
        entityIds[name]?.let { relations[id] = entities[it] }
    }
    return entities + relations.filterIndexed { index, _ -> relationIds.getValue(index) !in entityIds }
}

internal fun restoreSharedVectors(
    entities: Array<DoubleArray>,
    relations: Array<DoubleArray>,
    entityIds: Map<Int, String>,
    relationIds: Map<Int, String>,
) {
    val entityNames = entityIds.entries.associate { it.value to it.key }
    for ((id, name) in relationIds) {
        val entityId = entityNames[name] ?: continue
        if (!entities[entityId].contentEquals(relations[id])) {
            throw IOException("Inconsistent shared TransU vector: $name")
        }
        relations[id] = entities[entityId]
    }
}
