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

internal data class TransEDeviceBatch(val relations: INDArray, val samples: TransRDeviceSamples, val sampleCount: Long = relations.length())

internal data class ComplExDeviceBatch(
    val relations: INDArray,
    val samples: TransRDeviceSamples,
    val negativeMask: INDArray?,
    val negativeSamples: List<TransRDeviceSamples> = listOf(samples),
)

internal fun deviceHistogram(labels: INDArray, bins: Int): INDArray {
    val histogram = Nd4j.zeros(DataType.INT, bins.toLong())
    val bincount = BinCount()
    bincount.addInputArgument(labels, Nd4j.ones(DataType.INT, labels.length()))
    bincount.addIArgument(bins, bins)
    bincount.addOutputArgument(histogram)
    Nd4j.exec(bincount)
    return histogram
}

internal fun tripleNegativeSampler(
    entityCount: Int, heads: List<Int>, tails: List<Int>, relations: List<Int>, probabilities: DoubleArray,
): TransRNegativeSampler {
    val left = mutableMapOf<Int, MutableMap<Int, MutableList<Int>>>()
    val right = mutableMapOf<Int, MutableMap<Int, MutableList<Int>>>()
    for (i in heads.indices) {
        left.getOrPut(relations[i]) { mutableMapOf() }.getOrPut(heads[i]) { mutableListOf() }.add(tails[i])
        right.getOrPut(relations[i]) { mutableMapOf() }.getOrPut(tails[i]) { mutableListOf() }.add(heads[i])
    }
    return TransRNegativeSampler(entityCount, heads, tails, relations, left, right, probabilities)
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
    private val originalRelations: INDArray
    private val eligibleCount: Int
    private val eligibleIndices: INDArray?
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
        eligibleCount = eligible.count { it }
        eligibleIndices = if (eligibleCount in 1 until positiveCount) {
            Nd4j.createFromArray(*eligible.indices.filter { eligible[it] }.toIntArray())
        } else {
            null
        }
        // Unusable positives are assigned to a final, skipped histogram bin.
        positiveRelations = Nd4j.createFromArray(*IntArray(heads.size) { if (eligible[it]) relations[it] else relationCount })
        originalRelations = if (eligibleCount == positiveCount) positiveRelations else Nd4j.createFromArray(*relations.toIntArray())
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

    private fun randomIndices(count: Int, upperBound: Int): INDArray =
        Nd4j.math().min(
            Nd4j.rand(DataType.DOUBLE, count.toLong()).muli(upperBound).castTo(DataType.INT),
            Nd4j.scalar(DataType.INT, upperBound - 1),
        )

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
                val selected = randomIndices(count, positiveCount)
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

    /** TransE has no relation-specific projection matrix, so batches can mix relations. */
    fun forEachTranslationBatch(samples: Int, batchSize: Int, action: (TransEDeviceBatch) -> Unit) {
        require(samples >= 0 && batchSize > 0)
        if (eligibleCount == 0) return
        var remaining = samples
        val windowSize = maxOf(1, 8192 / batchSize) * batchSize
        while (remaining > 0) {
            val count = minOf(remaining, windowSize)
            workspace.notifyScopeEntered().use {
                val raw = randomIndices(count, positiveCount)
                // A fully blocked positive was skipped by the CPU sampler.
                // Conditional on the number of valid draws, sample uniformly
                // from the eligible IDs without transferring individual IDs.
                val usable = if (eligibleIndices == null) count else {
                    ops.gather(positiveRelations, raw, 0).lt(relationCount).castTo(DataType.INT).sumNumber().toInt()
                }
                if (usable > 0) {
                    val selected = eligibleIndices?.let { ops.gather(it, randomIndices(usable, eligibleCount), 0) } ?: raw
                    val relations = ops.gather(positiveRelations, selected, 0)
                    val endpoints = sampleDevice(selected)
                    for (start in 0 until usable step batchSize) {
                        val end = start + minOf(batchSize, usable - start)
                        action(TransEDeviceBatch(relations.get(NDArrayIndex.interval(start.toLong(), end.toLong())), endpoints.slice(start, end)))
                    }
                }
            }
            remaining -= count
        }
    }

    /** ComplEx learns every positive, including positives with no valid corruption. */
    fun forEachLabeledBatch(samples: Int, batchSize: Int, action: (ComplExDeviceBatch) -> Unit) {
        require(samples >= 0 && batchSize > 0)
        forEachLabeledBatchSizes((0 until samples step batchSize).map { minOf(batchSize, samples - it) }, 1, action)
    }

    fun forEachLabeledBatchSizes(batchSizes: List<Int>, negativeRatio: Int, action: (ComplExDeviceBatch) -> Unit) {
        require(batchSizes.all { it > 0 } && negativeRatio >= 0)
        if (batchSizes.isEmpty()) return
        for (window in batchSizes.chunked(maxOf(1, 8192 / batchSizes.max()))) {
            workspace.notifyScopeEntered().use {
                val selected = randomIndices(window.sum(), positiveCount)
                val relations = ops.gather(originalRelations, selected, 0)
                val valid = if (eligibleCount == positiveCount) null else ops.gather(positiveRelations, selected, 0).lt(relationCount)
                val heads = ops.gather(positiveHeads, selected, 0)
                val tails = ops.gather(positiveTails, selected, 0)
                val negatives = List(negativeRatio) {
                    val sampled = sampleDevice(selected)
                    if (valid == null) sampled else TransRDeviceSamples(heads, tails,
                        ops.where(sampled.negativeHeads, heads, valid), ops.where(sampled.negativeTails, tails, valid))
                }
                val endpoints = negatives.firstOrNull() ?: TransRDeviceSamples(heads, tails, heads, tails)
                var start = 0
                for (size in window) {
                    val end = start + size
                    val interval = NDArrayIndex.interval(start.toLong(), end.toLong())
                    action(ComplExDeviceBatch(relations.get(interval), endpoints.slice(start, end),
                        valid?.get(interval), negatives.map { it.slice(start, end) }))
                    start = end
                }
            }
        }
    }

    /** Visit each positive once, retaining TransH's shuffled-epoch sampling. */
    fun forEachShuffledBatch(batchSizes: List<Int>, onEmptyBatch: () -> Unit = {}, action: (TransEDeviceBatch) -> Unit) {
        require(batchSizes.all { it > 0 } && batchSizes.sum() == positiveCount)
        if (eligibleCount == 0) {
            batchSizes.forEach { _ -> onEmptyBatch() }
            return
        }
        epochWorkspace.notifyScopeEntered().use {
            // GPU sort indices are bounded to retain exact IDs in this ND4J release.
            // For blocked positives keep the original batch denominator when filtering.
            val hostOrder = if (eligibleCount != positiveCount || positiveCount > 1_048_576) {
                eligible.indices.shuffled()
            } else null
            val deviceOrder = if (hostOrder == null) {
                if (positiveCount == 1) Nd4j.createFromArray(0)
                else Nd4j.sortWithIndices(Nd4j.rand(DataType.DOUBLE, positiveCount.toLong()), 0, true)[0].castTo(DataType.INT)
            } else null
            var offset = 0
            for (window in batchSizes.chunked(maxOf(1, 8192 / batchSizes.max()))) {
                workspace.notifyScopeEntered().use {
                    val end = offset + window.sum()
                    val counts = if (hostOrder == null) window else {
                        var start = offset
                        window.map { size ->
                            hostOrder.subList(start, start + size).count(::canSample).also { start += size }
                        }
                    }
                    val selected = if (deviceOrder != null) {
                        deviceOrder.get(NDArrayIndex.interval(offset.toLong(), end.toLong()))
                    } else {
                        val valid = checkNotNull(hostOrder).subList(offset, end).filter(::canSample)
                        if (valid.isEmpty()) null else Nd4j.createFromArray(*valid.toIntArray())
                    }
                    if (selected != null) {
                        val relations = ops.gather(positiveRelations, selected, 0)
                        val endpoints = sampleDevice(selected)
                        var start = 0
                        for ((index, count) in counts.withIndex()) {
                            if (count > 0) {
                                val stop = start + count
                                action(TransEDeviceBatch(
                                    relations.get(NDArrayIndex.interval(start.toLong(), stop.toLong())),
                                    endpoints.slice(start, stop), window[index].toLong(),
                                ))
                                start = stop
                            } else onEmptyBatch()
                        }
                    } else window.forEach { _ -> onEmptyBatch() }
                    offset = end
                }
            }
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
        eligibleIndices?.close()
        if (originalRelations !== positiveRelations) originalRelations.close()
        listOf(positiveHeads, positiveTails, positiveRelations, headOffsets, tailOffsets, headCounts, tailCounts, probabilities, blockedRanks)
            .forEach { it.close() }
    }
}
