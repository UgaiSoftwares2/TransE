package com.fujitsu.labs.transe

import java.net.URI

internal fun graphIdentifier(value: String): String {
    val uri = requireNotNull(runCatching { URI(value) }.getOrNull()) { "Invalid graph identifier: $value" }
    require(value.isNotBlank()) { "Graph identifier must not be empty" }
    return if (uri.isAbsolute) value else "http://ex.com/$value"
}

internal fun validateCsvModel(
    model: Embedding,
    csv: RDFModel,
) {
    require(csv.entities.all { it in model.entity2id } && csv.relations.all { it in model.relation2id }) {
        "Saved model identifiers do not match the CSV graph. Retrain with -s using the current CSV loader."
    }
}
