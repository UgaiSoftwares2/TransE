package com.fujitsu.labs.transe

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking

class Evaluater {

    fun evalTail(triples: List<Triple<String, String, String>>, transE: Embedding) : Double{
        var ret = 0.0
            triples.forEach {
                    val predict0 = transE.predictTail0(it.first, it.third)
                    val rank =  predict0.toList().indexOf(Pair(it.second, predict0[it.second])) + 1.0
                        ret += rank
                    println(rank)
        }
        return ret/triples.size
    }

    fun evalRelation(triples: List<Triple<String, String, String>>, transE: Embedding) : Double{
        var ret = 0.0
        triples.forEach {
            val predict0 = transE.predictRelation0(it.first, it.second)
            val rank =  predict0.toList().indexOf(Pair(it.third, predict0[it.third])) + 1.0
            ret += rank
            println(rank)
        }
        return ret/triples.size
    }

}