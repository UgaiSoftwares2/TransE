package com.fujitsu.labs.transe

import org.nd4j.linalg.api.buffer.DataType
import org.nd4j.linalg.api.memory.conf.WorkspaceConfiguration
import org.nd4j.linalg.api.memory.enums.LearningPolicy
import org.nd4j.linalg.api.memory.enums.SpillPolicy
import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.linalg.factory.ops.NDBase
import org.nd4j.linalg.indexing.NDArrayIndex

internal data class TransRDeviceSamples(
    val heads: INDArray,
    val tails: INDArray,
    val negativeHeads: INDArray,
    val negativeTails: INDArray,
) {
    fun slice(start: Int, end: Int): TransRDeviceSamples {
        val interval = NDArrayIndex.interval(start.toLong(), end.toLong())
        return TransRDeviceSamples(heads.get(interval), tails.get(interval), negativeHeads.get(interval), negativeTails.get(interval))
    }
}

/** Samples uniformly from the complement of each sorted positive-neighbour list. */
internal class TransRNegativeSampler(
    private val entityCount: Int,
    heads: List<Int>,
    tails: List<Int>,
    relations: List<Int>,
    leftEntity: Map<Int, Map<Int, List<Int>>>,
    rightEntity: Map<Int, Map<Int, List<Int>>>,
    tailProbabilities: DoubleArray,
) : AutoCloseable {
    private data class Context(val offset: Int, val count: Int)

    // For sorted forbidden IDs f[j], f[j]-j is the number of valid IDs
    // strictly below that forbidden ID. Store a sentinel after each list.
    private fun contexts(
        adjacency: Map<Int, Map<Int, List<Int>>>,
        thresholds: MutableList<Int>,
    ): Map<Int, Map<Int, Context>> =
        adjacency.mapValues { (_, endpoints) ->
            endpoints.mapValues { (_, blocked) ->
                val sorted = blocked.distinct().sorted()
                val context = Context(thresholds.size, sorted.size)
                for ((index, id) in sorted.withIndex()) thresholds.add(id - index)
                thresholds.add(Int.MAX_VALUE)
                context
            }
        }

    private val maxBlocked: IntArray
    private val eligible: BooleanArray
    private val positiveHeads = Nd4j.createFromArray(*heads.toIntArray())
    private val positiveTails = Nd4j.createFromArray(*tails.toIntArray())
    private val headOffsets: INDArray
    private val tailOffsets: INDArray
    private val headCounts: INDArray
    private val tailCounts: INDArray
    private val probabilities = Nd4j.createFromArray(*relations.map { tailProbabilities[it] }.toDoubleArray())
    private val blockedRanks: INDArray
    private val ops = NDBase()

    init {
        val thresholds = mutableListOf<Int>()
        val tailContexts = contexts(leftEntity, thresholds)
        val headContexts = contexts(rightEntity, thresholds)
        val tailsBlocked = heads.indices.map { tailContexts.getValue(relations[it]).getValue(heads[it]) }
        val headsBlocked = heads.indices.map { headContexts.getValue(relations[it]).getValue(tails[it]) }
        maxBlocked = IntArray(heads.size) { maxOf(tailsBlocked[it].count, headsBlocked[it].count) }
        eligible = BooleanArray(heads.size) { tailsBlocked[it].count < entityCount || headsBlocked[it].count < entityCount }
        headOffsets = Nd4j.createFromArray(*headsBlocked.map { it.offset }.toIntArray())
        tailOffsets = Nd4j.createFromArray(*tailsBlocked.map { it.offset }.toIntArray())
        headCounts = Nd4j.createFromArray(*headsBlocked.map { it.count }.toIntArray())
        tailCounts = Nd4j.createFromArray(*tailsBlocked.map { it.count }.toIntArray())
        blockedRanks = Nd4j.createFromArray(*thresholds.toIntArray())
    }

    private val workspace = Nd4j.getWorkspaceManager().createNewWorkspace(
        WorkspaceConfiguration.builder()
            .policyLearning(LearningPolicy.OVER_TIME)
            .cyclesBeforeInitialization(3)
            .policySpill(SpillPolicy.REALLOCATE)
            .build(),
    )

    fun canSample(index: Int): Boolean = eligible[index]

    /** The sampled endpoints remain on the backend for the duration of [action]. */
    fun withSamples(indices: IntArray, action: (TransRDeviceSamples) -> Unit) {
        require(indices.isNotEmpty() && indices.all(::canSample))
        val size = indices.size.toLong()
        workspace.notifyScopeEntered().use {
            val selected = Nd4j.createFromArray(*indices)
            val heads = ops.gather(positiveHeads, selected, 0)
            val tails = ops.gather(positiveTails, selected, 0)
            val headBlocked = ops.gather(headCounts, selected, 0)
            val tailBlocked = ops.gather(tailCounts, selected, 0)
            val preferTail = Nd4j.rand(DataType.DOUBLE, size).lt(ops.gather(probabilities, selected, 0))
            val preferOrHeadUnavailable = preferTail.castTo(DataType.INT).addi(headBlocked.eq(entityCount).castTo(DataType.INT))
            val corruptTail = preferOrHeadUnavailable.gt(0).castTo(DataType.INT)
                .muli(tailBlocked.lt(entityCount).castTo(DataType.INT)).gt(0)
            val count = ops.where(tailBlocked, headBlocked, corruptTail)
            val offset = ops.where(ops.gather(tailOffsets, selected, 0), ops.gather(headOffsets, selected, 0), corruptTail)
            val valid = count.rsub(entityCount)
            val rank = Nd4j.math().min(
                Nd4j.rand(DataType.DOUBLE, size).muli(valid.castTo(DataType.DOUBLE)).castTo(DataType.INT),
                valid.sub(1),
            )

            // Parallel upper-bound search: skip the forbidden IDs at or below
            // the sampled complement rank. No rejection loop or dense graph
            // adjacency matrix is needed, even for nearly complete contexts.
            var low = Nd4j.zeros(DataType.INT, size)
            var high = count
            var limit = indices.maxOf { maxBlocked[it] }
            val rankAfter = rank.add(1)
            while (limit > 0) {
                val middle = high.sub(low).divi(2).addi(low)
                val advance = ops.gather(blockedRanks, offset.add(middle), 0).lt(rankAfter)
                low = ops.where(middle.add(1), low, advance)
                high = ops.where(high, middle, advance)
                limit /= 2
            }
            val replacement = rank.addi(low)
            val negativeHeads = ops.where(heads, replacement, corruptTail)
            val negativeTails = ops.where(replacement, tails, corruptTail)
            action(TransRDeviceSamples(heads, tails, negativeHeads, negativeTails))
            Nd4j.getExecutioner().commit()
        }
    }

    override fun close() {
        workspace.destroyWorkspace()
        listOf(positiveHeads, positiveTails, headOffsets, tailOffsets, headCounts, tailCounts, probabilities, blockedRanks)
            .forEach { it.close() }
    }
}
