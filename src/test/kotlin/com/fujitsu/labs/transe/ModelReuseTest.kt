package com.fujitsu.labs.transe

import org.junit.Assert.assertEquals
import org.junit.Test

class ModelReuseTest {
    @Test
    fun replacingGraphClearsTrainingAndPredictionState() {
        val params = kotlin.io.path.createTempFile().toFile()
        params.deleteOnExit()
        params.writeText("n=2\nrate=0.001\nmethod=0\nmargin=10.0\nl1Flag=false\nnbatches=100\nnepoch=1\n")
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
}
