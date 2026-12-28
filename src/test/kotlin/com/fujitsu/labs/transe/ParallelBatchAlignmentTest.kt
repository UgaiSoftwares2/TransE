package com.fujitsu.labs.transe

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test
import java.io.ObjectOutputStream
import java.nio.file.Files

class ParallelBatchAlignmentTest {
    private fun configuration(
        threads: Int,
        l1: Boolean,
        optimizer: String,
    ): String {
        val file = Files.createTempFile("aligned-batch", ".properties").toFile()
        file.deleteOnExit()
        file
            .writeText(
                "n=3\nrate=0.001\nmargin=10\nmethod=0\nl1Flag=$l1\nnbatches=1\nnepoch=0\nthreads=$threads\noptimizer=$optimizer\ntransr.relationDimension=2\ntransr.pretrainEpochs=0\n",
            )
        return file.path
    }

    private fun setField(
        model: Embedding,
        name: String,
        value: Any,
    ) {
        model.javaClass
            .getDeclaredField(name)
            .apply { isAccessible = true }
            .set(model, value)
    }

    private fun matrixRows(model: TransR): Array<DoubleArray> {
        @Suppress("UNCHECKED_CAST")
        val matrices =
            model.javaClass
                .getDeclaredField("a")
                .apply { isAccessible = true }
                .get(model) as Array<Array<DoubleArray>>
        return matrices.flatMap { it.toList() }.toTypedArray()
    }

    private fun normals(model: TransH): Array<DoubleArray> {
        @Suppress("UNCHECKED_CAST")
        return model.javaClass
            .getDeclaredField("normals")
            .apply { isAccessible = true }
            .get(model) as Array<DoubleArray>
    }

    private fun initialize(model: Embedding) {
        model.entityVec = arrayOf(doubleArrayOf(0.6, 0.5, 0.1), doubleArrayOf(0.2, -0.7, 0.4), doubleArrayOf(-0.2, 0.2, 0.5))
        model.relationVec = if (model is TransR) arrayOf(doubleArrayOf(0.2, -0.1)) else arrayOf(doubleArrayOf(0.2, -0.1, 0.3))
        when (model) {
            is TransH -> {
                setField(model, "trainingEntities", model.entityVec)
                setField(model, "normals", arrayOf(doubleArrayOf(0.6, 0.8, 0.0)))
            }

            is TransR -> {
                setField(model, "trainingEntities", model.entityVec)
                setField(model, "a", arrayOf(arrayOf(doubleArrayOf(1.0, 0.0), doubleArrayOf(0.0, 1.0), doubleArrayOf(0.1, 0.2))))
            }
        }
    }

    private fun compareRows(
        first: Array<DoubleArray>,
        second: Array<DoubleArray>,
    ) {
        assertEquals(first.size, second.size)
        for (i in first.indices) assertArrayEquals(first[i], second[i], 1e-10)
    }

    @Test
    fun parallelBatchesMatchSequentialIncludingSharedRowsAndAdam() {
        val factories: List<(String) -> Embedding> = listOf(::TransE, ::TransH, ::TransR)
        for (optimizer in listOf("default", "adam")) {
            for (l1 in listOf(true, false)) {
                for (factory in factories) {
                    val sequential = factory(configuration(1, l1, optimizer))
                    val parallel = factory(configuration(8, l1, optimizer))
                    initialize(sequential)
                    initialize(parallel)
                    for (model in listOf(sequential, parallel)) {
                        repeat(2) {
                            when (model) {
                                is TransE -> {
                                    model
                                        .updateBatch(
                                            List(257) {
                                                TransE.TrainingPair(
                                                    0,
                                                    1,
                                                    0,
                                                    if (it % 2 ==
                                                        0
                                                    ) {
                                                        0
                                                    } else {
                                                        2
                                                    },
                                                    if (it % 2 == 0) 2 else 1,
                                                )
                                            },
                                        )
                                }

                                is TransH -> {
                                    model
                                        .updateBatch(
                                            List(257) {
                                                TransH.TrainingPair(
                                                    0,
                                                    1,
                                                    0,
                                                    if (it % 2 ==
                                                        0
                                                    ) {
                                                        0
                                                    } else {
                                                        2
                                                    },
                                                    if (it % 2 == 0) 2 else 1,
                                                )
                                            },
                                        )
                                }

                                is TransR -> {
                                    model
                                        .updateBatch(
                                            List(257) {
                                                TransR.TrainingPair(
                                                    0,
                                                    1,
                                                    0,
                                                    if (it % 2 ==
                                                        0
                                                    ) {
                                                        0
                                                    } else {
                                                        2
                                                    },
                                                    if (it % 2 == 0) 2 else 1,
                                                )
                                            },
                                        )
                                }
                            }
                        }
                    }
                    compareRows(sequential.entityVec, parallel.entityVec)
                    compareRows(sequential.relationVec, parallel.relationVec)
                    if (sequential is TransH && parallel is TransH) compareRows(normals(sequential), normals(parallel))
                    if (sequential is TransR && parallel is TransR) compareRows(matrixRows(sequential), matrixRows(parallel))
                    val loss = Embedding::class.java.getDeclaredField("res").apply { isAccessible = true }
                    assertEquals(loss.getDouble(sequential), loss.getDouble(parallel), 1e-9)
                }
            }
        }
    }

    @Test
    fun olderCoroutineFilesCanBeLoadedAndResavedInTransUFormat() {
        val old = Files.createTempFile("legacy-coroutine", ".bin")
        val saved = Files.createTempFile("aligned-coroutine", ".bin")
        try {
            val factories: List<(String) -> Embedding> = listOf(::TransE, ::TransH, ::TransR)
            for (factory in factories) {
                val model = factory(configuration(8, true, "default"))
                val e = arrayOf(doubleArrayOf(0.0, 0.0), doubleArrayOf(1.0, 2.0))
                val r = arrayOf(doubleArrayOf(0.0, 2.0))
                ObjectOutputStream(Files.newOutputStream(old)).use { output ->
                    output.writeObject(e)
                    output.writeObject(r)
                    output.writeObject(mapOf(0 to "A", 1 to "B"))
                    output.writeObject(mapOf(0 to "r"))
                    output.writeObject(mapOf("A" to 0, "B" to 1))
                    output.writeObject(mapOf("r" to 0))
                    if (model is TransH) output.writeObject(arrayOf(doubleArrayOf(1.0, 0.0)))
                    if (model is TransR) output.writeObject(arrayOf(arrayOf(doubleArrayOf(1.0, 0.0), doubleArrayOf(0.0, 1.0))))
                }
                model.loadVectors(old.toString())
                assertEquals(if (model is TransH) 0.0 else 1.0, model.predictTail0("A", "r").getValue("B"), 1e-12)
                model.saveVectors(saved.toString())
                val restored = factory(configuration(8, true, "default"))
                restored.loadVectors(saved.toString())
                assertEquals(model.predictTail0("A", "r"), restored.predictTail0("A", "r"))
            }
        } finally {
            Files.deleteIfExists(old)
            Files.deleteIfExists(saved)
        }
    }
}
