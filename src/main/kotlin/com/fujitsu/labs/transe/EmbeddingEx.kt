package com.fujitsu.labs.transe

import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.InputStream
import java.io.ObjectInputStream
import java.io.ObjectOutputStream
import java.util.Properties
import java.util.SplittableRandom
import java.util.concurrent.ThreadLocalRandom
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import mu.KotlinLogging
import smile.clustering.KMeans
import smile.math.distance.EuclideanDistance
import smile.neighbor.KDTree
import smile.neighbor.Neighbor

abstract class EmbeddingEx : Embedding {

    private val logger = KotlinLogging.logger {}
    var trainData: MutableMap<Triple<Int, Int, Int>, Int> = mutableMapOf()
    constructor(fileName: String) : super(fileName)
    constructor() : super()

    abstract fun getHeadDistance(head: Int, relation: Int, tail: Int) : Double
}
