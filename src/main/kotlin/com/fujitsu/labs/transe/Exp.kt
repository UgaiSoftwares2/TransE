package com.fujitsu.labs.transe

/**
 * 予測する3つ組を格納する.
 */
data class Exp(
    val head: String,
    val relation: String,
    val tail: String,
    val valName: String,
    val varLocation: String,
    val score: Double,
)
