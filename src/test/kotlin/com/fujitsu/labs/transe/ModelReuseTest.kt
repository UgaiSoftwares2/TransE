package com.fujitsu.labs.transe

import org.junit.Assert.assertEquals
import org.junit.Test

class ModelReuseTest {
    @Test
    fun replacingGraphClearsTrainingAndPredictionState() {
        val params = kotlin.io.path.createTempFile().toFile()
        params.deleteOnExit()
        params.writeText("n=2\nrate=0.001\nmethod=0\nmargin=10.0\nl1Flag=false\nnbatches=1\nnepoch=1\n")
        for (model in listOf(TransE(params.path), TransR(params.path), ComplEx(params.path))) {
            model.prepare(listOf("A", "B", "C"), listOf("r"), listOf(Triple("A", "B", "r"))).run()
            model.predictTail0("A", "r")
            model.prepare(listOf("D", "E"), listOf("s"), listOf(Triple("D", "E", "s"))).run()
            assertEquals(setOf("D", "E"), model.entity2id.keys)
            assertEquals(setOf("s"), model.relation2id.keys)
            assertEquals(setOf("D", "E"), model.predictTail0("D", "s").keys)
            if (model is TransR) assertEquals(setOf("s"), model.getRelationMatrixMap().keys)
        }
    }

    @Test
    fun loadingReplacesCachedPredictions() {
        val params = kotlin.io.path.createTempFile().toFile()
        params.deleteOnExit()
        params.writeText("n=2\nrate=0.001\nmethod=0\nmargin=10.0\nl1Flag=false\nnbatches=1\nnepoch=1\n")
        val file = kotlin.io.path.createTempFile().toFile()
        file.deleteOnExit()
        for (factory in listOf<() -> Embedding>({ TransE(params.path) }, { TransR(params.path) }, { ComplEx(params.path) })) {
            val model = factory()
            model.prepare(listOf("A", "B"), listOf("r"), listOf(Triple("A", "B", "r"))).run()
            model.predictTail0("A", "r")
            if (model is TransR) model.getRelationMatrixMap()
            val fresh = factory()
            fresh.prepare(listOf("D", "E"), listOf("s"), listOf(Triple("D", "E", "s"))).run()
            fresh.saveVectors(file.path)
            model.loadVectors(file.path)
            val restored = factory()
            restored.loadVectors(file.path)
            assertEquals(restored.predictTail0("D", "s"), model.predictTail0("D", "s"))
            if (model is TransR && restored is TransR) assertEquals(restored.getRelationMatrixMap(), model.getRelationMatrixMap())
        }
    }
}
