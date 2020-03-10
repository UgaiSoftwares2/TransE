package com.fujitsu.labs.transe.reaction

import com.fujitsu.labs.transe.Embedding
import smile.clustering.KMeans
import smile.neighbor.KDTree

class Cluster(patients: List<String>, private val transE : Embedding) {
    private val prefix = "http://pavo.ling.flab.fujitsu.co.jp/Reaction/"
    private val ret : MutableList<String> = mutableListOf()
    private val kMeans : KMeans
    init {
        val eList: MutableList<DoubleArray> = mutableListOf()
        val idList: MutableList<String> = mutableListOf()
        println( patients )
        patients.forEach {
            eList.add(transE.entityVec[transE.entity2id["${prefix}${it}"]!!])
            idList.add("${prefix}${it}")
            println("${it}")
        }
        val eArray: Array<DoubleArray> = eList.toTypedArray()
        kMeans = KMeans.fit(eArray, 3)

        val kdtree = KDTree(eArray, idList.toTypedArray())
        kMeans.centroids.forEach {
            ret.add(kdtree.nearest(it).value.replace(prefix,""))
        }
    }

    fun cluster() : List<String> {
        return ret
    }

    fun predict(p: String) : Int {
        val vec = transE.entityVec[transE.entity2id["${prefix}${p}"]!!]
        return kMeans.predict(vec)
    }
}
