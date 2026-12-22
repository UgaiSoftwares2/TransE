package com.fujitsu.labs.transe

import org.junit.Assert.assertEquals
import org.junit.Test

class VectorIdentifierRestoreTest {
    @Test
    fun restoresPredictionAndEvaluation() {
        val params = kotlin.io.path.createTempFile().toFile()
        params.deleteOnExit()
        params.writeText("n=2\nrate=0.001\nmethod=0\nmargin=10.0\nl1Flag=false\nnbatches=100\nnepoch=1\n")
        val triples = listOf(Triple("A", "B", "r"))
        for (model in listOf(TransE(params.path), ComplEx(params.path))) {
            model.prepare(listOf("A", "B"), listOf("r"), triples).run()
            val file = kotlin.io.path.createTempFile().toFile()
            file.deleteOnExit()
            model.saveVectors(file.path)
            val restored = if (model is TransE) TransE(params.path) else ComplEx(params.path)
            restored.loadVectors(file.path)
            assertEquals(model.entity2id, restored.entity2id)
            assertEquals(model.relation2id, restored.relation2id)
            assertEquals(model.predictTail0("A", "r"), restored.predictTail0("A", "r"))
            assertEquals(Evaluater().evalTail(triples, model), Evaluater().evalTail(triples, restored), 0.0)
        }
    }
}
