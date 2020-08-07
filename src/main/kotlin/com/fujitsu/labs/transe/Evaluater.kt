package com.fujitsu.labs.transe

import mu.KotlinLogging

class Evaluater {
    private val logger = KotlinLogging.logger {}
    fun evalTail0(triples: List<Triple<String, String, String>>, candidates: Set<String>, transE: Embedding): Double {
        var ret = 0.0
        var zero = 0
        var skip = 0
        val entities = transE.entity2id.keys
        logger.debug("getEntities")

        val relations = transE.relation2id.keys
        logger.debug("getRelations")
        triples.forEach {
            if (entities.contains(it.first) && entities.contains(it.second) && relations.contains(it.third)) {
                val predict0 = transE.predictTail00(it.first, it.third, candidates)
                val rank = predict0.toList().indexOf(Pair(it.second, predict0[it.second]))
                logger.debug("Rank = $rank")
                if (rank == -1) {
                    zero++
                } else {
                    ret += (rank + 1)
                }
            } else {
                skip++
            }
        }
        logger.info("Self = $zero")
        logger.info("Skip = $skip")
        return ret / (triples.size - zero - skip)
    }

    fun evalTail(triples: List<Triple<String, String, String>>, transE: Embedding): Double {
        var ret = 0.0
        var zero = 0
        var skip = 0
        val entities = transE.entity2id.keys
        logger.debug("getEntities")

        val relations = transE.relation2id.keys
        logger.debug("getRelations")
        triples.forEach {
            if (entities.contains(it.first) && entities.contains(it.second) && relations.contains(it.third)) {
                val predict0 = transE.predictTail0(it.first, it.third)
                val rank = predict0.toList().indexOf(Pair(it.second, predict0[it.second]))
                logger.debug("Rank = $rank")
                if (rank == -1) {
                    zero++
                } else {
                    ret += (rank + 1)
                }
            } else {
                skip++
            }
        }
        logger.info("Self = $zero")
        logger.info("Skip = $skip")
        return ret / (triples.size - zero - skip)
    }

    fun evalHead(triples: List<Triple<String, String, String>>, transE: Embedding): Double {
        var ret = 0.0
        var zero = 0
        var skip = 0
        val entities = transE.entity2id.keys
        logger.debug("getEntities")

        val relations = transE.relation2id.keys
        logger.debug("getRelations")
        triples.forEach {
            if (entities.contains(it.first) && entities.contains(it.second) && relations.contains(it.third)) {
                val predict0 = transE.predictHead0(it.third, it.second)
                val rank = predict0.toList().indexOf(Pair(it.first, predict0[it.first]))
                logger.debug("Rank = $rank")
                logger.debug("${predict0.size} : ${predict0.toList()[0]}")
                logger.debug("${predict0.size} : ${predict0.toList()[1]}")
                if (rank == -1) {
                    zero++
                } else {
                    ret += (rank + 1)
                }
            } else {
                skip++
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
            triples.forEach {
                    if (transE.entities!!.contains(it.first) && transE.entities!!.contains(it.second) && transE.relations!!.contains(it.third)) {
                        val predict0 = transE.predictRelation0(it.first, it.second)
                        val rank = predict0.toList().indexOf(Pair(it.third, predict0[it.third]))
                        if (rank == -1) {
                                zero++
                        } else {
                                ret += (rank + 1)
                        }
                    } else {
                            skip++
                    }
            }
        logger.info("Self = $zero")
        logger.info("Skip = $skip")
        return ret / (triples.size - zero - skip)
    }
}
