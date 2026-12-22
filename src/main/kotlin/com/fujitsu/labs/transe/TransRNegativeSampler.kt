package com.fujitsu.labs.transe

import org.nd4j.linalg.api.buffer.DataType
import org.nd4j.linalg.api.memory.conf.WorkspaceConfiguration
import org.nd4j.linalg.api.memory.enums.LearningPolicy
import org.nd4j.linalg.api.memory.enums.SpillPolicy
import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.api.ops.impl.transforms.BinCount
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

internal data class TransRDeviceBatch(val relation: Int, val samples: TransRDeviceSamples)

internal fun deviceHistogram(labels: INDArray, bins: Int): INDArray {
    val histogram = Nd4j.zeros(DataType.INT, bins.toLong())
    val bincount = BinCount()
    bincount.addInputArgument(labels, Nd4j.ones(DataType.INT, labels.length()))
    bincount.addIArgument(bins, bins)
    bincount.addOutputArgument(histogram)
    Nd4j.exec(bincount)
    return histogram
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
    private data class Batch(val relation: Int, val start: Int, val end: Int)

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
    private val relationCount = tailProbabilities.size
    private val positiveCount = heads.size
    private val positiveRelations: INDArray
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
        // Unusable positives are assigned to a final, skipped histogram bin.
        positiveRelations = Nd4j.createFromArray(*IntArray(heads.size) { if (eligible[it]) relations[it] else relationCount })
        headOffsets = Nd4j.createFromArray(*headsBlocked.map { it.offset }.toIntArray())
        tailOffsets = Nd4j.createFromArray(*tailsBlocked.map { it.offset }.toIntArray())
        headCounts = Nd4j.createFromArray(*headsBlocked.map { it.count }.toIntArray())
        tailCounts = Nd4j.createFromArray(*tailsBlocked.map { it.count }.toIntArray())
        blockedRanks = Nd4j.createFromArray(*thresholds.toIntArray())
    }

    private val workspaceConfiguration = WorkspaceConfiguration.builder()
        .policyLearning(LearningPolicy.OVER_TIME)
        .cyclesBeforeInitialization(3)
        .policySpill(SpillPolicy.REALLOCATE)
        .build()
    private val workspace = Nd4j.getWorkspaceManager().createNewWorkspace(workspaceConfiguration)
    private val epochWorkspace = Nd4j.getWorkspaceManager().createNewWorkspace(workspaceConfiguration)

    fun canSample(index: Int): Boolean = eligible[index]

    /** Positive IDs and relation grouping stay on the backend; only bin counts reach the host. */
    fun forEachBatch(samples: Int, batchSize: Int, action: (Int, TransRDeviceSamples) -> Unit) {
        forEachWindow(samples, batchSize) { batches ->
            for (batch in batches) action(batch.relation, batch.samples)
        }
    }

    fun forEachWindow(samples: Int, batchSize: Int, action: (List<TransRDeviceBatch>) -> Unit) {
        require(samples >= 0 && batchSize > 0)
        var remaining = samples
        while (remaining > 0) {
            // sortWithIndices in this ND4J release uses floating-point indices.
            // Bound the sort to keep every index exact and temporary memory bounded.
            val count = minOf(remaining, 1_048_576)
            epochWorkspace.notifyScopeEntered().use {
                val selected = Nd4j.math().min(
                    Nd4j.rand(DataType.DOUBLE, count.toLong()).muli(positiveCount).castTo(DataType.INT),
                    Nd4j.scalar(DataType.INT, positiveCount - 1),
                )
                val relations = ops.gather(positiveRelations, selected, 0)
                val histogram = deviceHistogram(relations, relationCount + 1)
                val grouped = if (count == 1) selected else {
                    val order = Nd4j.sortWithIndices(relations, 0, true)[0].castTo(DataType.INT)
                    ops.gather(selected, order, 0)
                }

                val bins = histogram.toIntVector()
                val batches = mutableListOf<Batch>()
                var offset = 0
                for (relation in 0 until relationCount) {
                    val end = offset + bins[relation]
                    for (start in offset until end step batchSize) {
                        batches.add(Batch(relation, start, start + minOf(batchSize, end - start)))
                    }
                    offset = end
                }
                batches.shuffle()
                for (window in batches.chunked(maxOf(1, 8192 / batchSize))) {
                    workspace.notifyScopeEntered().use {
                        val indices = window.map { grouped.get(NDArrayIndex.interval(it.start.toLong(), it.end.toLong())) }
                        val windowSelected = if (indices.size == 1) indices.first() else Nd4j.concat(0, *indices.toTypedArray())
                        val endpoints = sampleDevice(windowSelected)
                        var start = 0
                        val deviceBatches = window.map { batch ->
                            val end = start + batch.end - batch.start
                            TransRDeviceBatch(batch.relation, endpoints.slice(start, end)).also { start = end }
                        }
                        action(deviceBatches)
                    }
                }
            }
            remaining -= count
        }
    }

    /** The sampled endpoints remain on the backend for the duration of [action]. */
    fun withSamples(indices: IntArray, action: (TransRDeviceSamples) -> Unit) {
        require(indices.isNotEmpty() && indices.all(::canSample))
        workspace.notifyScopeEntered().use {
            val selected = Nd4j.createFromArray(*indices)
            action(sampleDevice(selected, indices.maxOf { maxBlocked[it] }))
        }
    }

    private fun sampleDevice(selected: INDArray, searchLimit: Int? = null): TransRDeviceSamples {
        val size = selected.length()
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
        var limit = searchLimit ?: count.maxNumber().toInt()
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
        return TransRDeviceSamples(heads, tails, negativeHeads, negativeTails)
    }

    override fun close() {
        workspace.destroyWorkspace()
        epochWorkspace.destroyWorkspace()
        listOf(positiveHeads, positiveTails, positiveRelations, headOffsets, tailOffsets, headCounts, tailCounts, probabilities, blockedRanks)
            .forEach { it.close() }
    }
}
