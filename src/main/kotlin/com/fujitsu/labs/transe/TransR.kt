package com.fujitsu.labs.transe

import io.github.oshai.kotlinlogging.KotlinLogging

/**
 * TransRを用いた学習、予測を行うクラス.
 * @author ugai@fujitsu.com
 */
class TransR : Embedding {
    private val logger = KotlinLogging.logger {}

    private val leftEntity: MutableMap<Int, MutableMap<Int, MutableList<Int>>> = mutableMapOf()
    private val rightEntity: MutableMap<Int, MutableMap<Int, MutableList<Int>>> = mutableMapOf()
    private var relationTmp: Array<DoubleArray> = arrayOf()
    private var entityTmp: Array<DoubleArray> = arrayOf()
    private var leftMean: MutableMap<Int, Double> = mutableMapOf()
    private var rightMean: MutableMap<Int, Double> = mutableMapOf()
    private var leftVar: MutableMap<Int, Double> = mutableMapOf()
    private var rightVar: MutableMap<Int, Double> = mutableMapOf()
    private var a: Array<Array<DoubleArray>> = arrayOf()
    private var aTmp: Array<Array<DoubleArray>> = arrayOf()
    private var m: Int = 0

    constructor(fileName: String) : super(fileName)
    constructor() : super() {
        logger.debug { property.toString() }
    }

    override fun prepare(
        entities: List<String>,
        relations: List<String>,
        triples: List<Triple<String, String, String>>,
    ): TransR {
        for (i in 0 until entities.size) {
            entity2id[entities[i]] = i
            id2entity[i] = entities[i]
        }
        entityNum = entities.size
        for (i in 0 until relations.size) {
            relation2id[relations[i]] = i
            id2relation[i] = relations[i]
        }
        relationNum = relations.size
        for (triple in triples) {
            if (!entity2num.containsKey(entity2id[triple.first])) {
                entity2num[entity2id[triple.first]!!] = 0
            }
            entity2num[entity2id[triple.first]!!] = entity2num[entity2id[triple.first]]!! + 1
            if (!entity2num.containsKey(entity2id[triple.second])) {
                entity2num[entity2id[triple.second]!!] = 0
            }
            entity2num[entity2id[triple.second]!!] = entity2num[entity2id[triple.second]]!! + 1
            if (!leftEntity.containsKey(relation2id[triple.third])) {
                leftEntity[relation2id[triple.third]!!] = mutableMapOf()
            }
            if (!leftEntity[relation2id[triple.third]]!!.containsKey(entity2id[triple.first])) {
                leftEntity[relation2id[triple.third]]!![entity2id[triple.first]!!] = mutableListOf()
            }
            leftEntity[relation2id[triple.third]!!]!![entity2id[triple.first]!!]!!.add(entity2id[triple.second]!!)
            if (!rightEntity.containsKey(relation2id[triple.third])) {
                rightEntity.put(relation2id[triple.third]!!, mutableMapOf())
            }
            if (!rightEntity[relation2id[triple.third]]!!.containsKey(entity2id[triple.second])) {
                rightEntity[relation2id[triple.third]]!![entity2id[triple.second]!!] = mutableListOf()
            }
            rightEntity[relation2id[triple.third]!!]!![entity2id[triple.second]!!]!!.add(entity2id[triple.first]!!)
            add(entity2id[triple.first]!!, entity2id[triple.second]!!, relation2id[triple.third]!!)
        }
        for (i in 0 until relationNum) {
            var sum1 = 0.0
            var sum2 = 0.0
            var sum3 = 0.0
            leftEntity[i]!!.forEach {
                sum1 += 1.0
                sum2 += it.value.size.toDouble()
                sum3 += sqr(it.value.size.toDouble())
            }
            leftMean[i] = sum2 / sum1
            leftVar[i] = sum3 / sum1 - sqr(leftMean[i]!!)
        }
        for (i in 0 until relationNum) {
            var sum1 = 0.0
            var sum2 = 0.0
            var sum3 = 0.0
            rightEntity[i]!!.forEach {
                sum1 += 1.0
                sum2 += it.value.size.toDouble()
                sum3 += sqr(it.value.size.toDouble())
            }
            rightMean[i] = sum2 / sum1
            rightVar[i] = sum3 / sum1 - sqr(rightMean[i]!!)
        }
        logger.info { "relationNum=$relationNum" }
        logger.info { "entityNum=$entityNum" }
        return this
    }

    private fun calcSum(
        e1: Int,
        e2: Int,
        rel: Int,
        same: Int,
    ): Double {
        val e1Vec = DoubleArray(n)
        val e2Vec = DoubleArray(n)
        for (ii in 0 until m) {
            for (jj in 0 until n) {
                e1Vec[ii] += a[rel][jj][ii] * entityVec[e1][jj]
                e2Vec[ii] += a[rel][jj][ii] * entityVec[e2][jj]
            }
        }
        var sum = 0.0
        if (l1Flag) {
            for (ii in 0 until m) {
                sum += Math.abs(e2Vec[ii] - e1Vec[ii] - same * relationVec[rel][ii])
            }
        } else {
            for (ii in 0 until m) {
                sum += sqr(e2Vec[ii] - e1Vec[ii] - same * relationVec[rel][ii])
            }
        }
        return sum
    }

    override fun run() {
        m = n
        a = Array(relationNum) { Array(n) { DoubleArray(m) } }
        relationVec = Array(relationNum) { DoubleArray(n) }
        entityVec = Array(entityNum) { DoubleArray(n) }

        for (i in 0 until relationNum) {
            for (jj in 0 until n) {
                for (ii in 0 until m) {
                    if (ii == jj) {
                        a[i][jj][ii] = 1.0
                    } else {
                        a[i][jj][ii] = 0.0
                    }
                }
            }
        }
        for (i in 0 until relationNum) {
            for (ii in 0 until m) {
                relationVec[i][ii] = randn(0.0, 1.0 / m.toDouble(), -1.0, 1.0)
            }
        }
        for (i in 0 until entityNum) {
            for (ii in 0 until n) {
                entityVec[i][ii] = randn(0.0, 1.0 / n, -6.0 / Math.sqrt(n.toDouble()), 6.0 / Math.sqrt(n.toDouble()))
            }
            norm(entityVec[i])
        }

        bfgs()
    }

    private fun bfgs() {
        res = 0.0
        val batchsize = fbH.size / nbatches
        logger.info { "batchsize : $batchsize" }
        relationTmp = relationVec.clone()
        entityTmp = entityVec.clone()
        aTmp = a.clone()
        for (epoch in 0 until nepoch) {
            res = 0.0
            for (batch in 0 until nbatches) {
                for (k in 0 until batchsize) {
                    val i = randMax(fbH.size)
                    var j = randMax(entityNum)
                    var pr = 1000 * rightMean[fbR[i]]!! / (rightMean[fbR[i]]!! + leftMean[fbR[i]]!!)
                    if (method == 0) {
                        pr = 500.0
                    }
                    if (randMax(1000) < pr) {
                        while (ok.contains(Triple(fbH[i], fbR[i], j))) {
                            j = randMax(entityNum)
                        }
                        trainKb(fbH[i], fbL[i], fbR[i], fbH[i], j, fbR[i])
                    } else {
                        while (ok.contains(Triple(j, fbR[i], fbL[i]))) {
                            j = randMax(entityNum)
                        }
                        trainKb(fbH[i], fbL[i], fbR[i], j, fbL[i], fbR[i])
                    }
                    norm(relationTmp[fbR[i]])
                    norm(entityTmp[fbH[i]])
                    norm(entityTmp[fbL[i]])
                    norm(entityTmp[j])
                    norm(entityTmp[fbH[i]], aTmp[fbR[i]])
                    norm(entityTmp[fbL[i]], aTmp[fbR[i]])
                    norm(entityTmp[j], aTmp[fbR[i]])
                }
                relationVec = relationTmp
                entityVec = entityTmp
                a = aTmp
            }
            logger.info { "epoch:$epoch $res" }
        }
    }

    private fun gradient(
        e1_a: Int,
        e2_a: Int,
        rel_a: Int,
        e1_b: Int,
        e2_b: Int,
        rel_b: Int,
    ) {
        gradientOne(e1_a, e2_a, rel_a, -1, 1)
        gradientOne(e1_b, e2_b, rel_b, 1, 1)
    }

    private fun trainKb(
        e1_a: Int,
        e2_a: Int,
        rel_a: Int,
        e1_b: Int,
        e2_b: Int,
        rel_b: Int,
    ) {
        val sum1 = calcSum(e1_a, e2_a, rel_a, 1)
        val sum2 = calcSum(e1_b, e2_b, rel_b, 1)
        if (sum1 + margin > sum2) {
            res += margin + sum1 - sum2
            gradient(e1_a, e2_a, rel_a, e1_b, e2_b, rel_b)
        }
    }

    private fun gradientOne(
        e1: Int,
        e2: Int,
        rel: Int,
        belta: Int,
        same: Int,
    ) {
        for (ii in 0 until m) {
            var tmp1 = 0.0
            var tmp2 = 0.0
            for (jj in 0 until n) {
                tmp1 += a[rel][jj][ii] * entityVec[e1][jj]
                tmp2 += a[rel][jj][ii] * entityVec[e2][jj]
            }
            var x = 2 * (tmp2 - tmp1 - relationVec[rel][ii])
            if (l1Flag) {
                if (x > 0) {
                    x = 1.0
                } else {
                    x = -1.0
                }
            }
            for (jj in 0 until n) {
                aTmp[rel][jj][ii] -= belta.toDouble() * rate * x * (entityVec[e1][jj] - entityVec[e2][jj])
                entityTmp[e1][jj] -= belta.toDouble() * rate * x * a[rel][jj][ii]
                entityTmp[e2][jj] += belta.toDouble() * rate * x * a[rel][jj][ii]
            }
            relationTmp[rel][ii] -= same.toDouble() * belta.toDouble() * rate * x
        }
    }

    private fun norm(
        a: DoubleArray,
        aa: Array<DoubleArray>,
    ) {
        while (true) {
            var x = 0.0
            for (ii in 0 until m) {
                var tmp = 0.0
                for (jj in 0 until n) {
                    tmp += aa[jj][ii] * a[jj]
                }
                x += sqr(tmp)
            }
            if (x > 1) {
                val lambda = 1.0
                for (ii in 0 until m) {
                    var tmp = 0.0
                    for (jj in 0 until n) {
                        tmp += aa[jj][ii] * a[jj]
                    }
                    tmp *= 2.0
                    for (jj in 0 until n) {
                        aa[jj][ii] -= rate * lambda * tmp * a[jj]
                        a[jj] -= rate * lambda * tmp * aa[jj][ii]
                    }
                }
            } else {
                break
            }
        }
    }

    private fun sqr(x: Double): Double = x * x
}
