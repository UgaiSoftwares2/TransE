package com.fujitsu.labs.transe

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import mu.KotlinLogging

class Evaluater {
    private val logger = KotlinLogging.logger {}
    fun evalTail(triples: List<Triple<String, String, String>>, transE: Embedding): Double {
        var ret = 0.0
        var zero = 0
        var skip = 0
        runBlocking {
            triples.forEach {
                launch(Dispatchers.Default) {
                    if (transE.entity2id.keys.contains(it.first) && transE.entity2id.keys.contains(it.second) && transE.relation2id.keys.contains(it.third)) {
                        val predict0 = transE.predictTail0(it.first, it.third)
                        val rank = predict0.toList().indexOf(Pair(it.second, predict0[it.second]))
                        if (rank == -1) {
                            synchronized(zero) {
                                zero++
                            }
                        } else {
                            synchronized(ret) {
                                ret += (rank + 1)
                            }
                        }
                    } else {
                        synchronized(skip) {
                            skip++
                        }
                    }
                }
            }
        }
        logger.info("Self = $zero")
        logger.info("Skip = $skip")
        return ret / (triples.size - zero - skip)
    }

    fun evalRelation(triples: List<Triple<String, String, String>>, transE: Embedding): Double {
        var ret = 0.0
        var zero = 0
        var skip = 0
        runBlocking {
            triples.forEach {
                launch(Dispatchers.Default) {
                    if (transE.entities!!.contains(it.first) && transE.entities!!.contains(it.second) && transE.relations!!.contains(it.third)) {
                        val predict0 = transE.predictRelation0(it.first, it.second)
                        val rank = predict0.toList().indexOf(Pair(it.third, predict0[it.third]))
                        if (rank == -1) {
                            synchronized(zero) {
                                zero++
                            }
                        } else {
                            synchronized(ret) {
                                ret += (rank + 1)
                            }
                        }
                    } else {
                        synchronized(skip) {
                            skip++
                        }
                    }
                }
            }
        }
        logger.info("Self = $zero")
        logger.info("Skip = $skip")
        return ret / (triples.size - zero - skip)
    }
}
