package com.fujitsu.labs.transe

import org.junit.Assert.assertEquals
import org.junit.Test

class UnusedRelationTest {
    @Test
    fun unusedRelationsAreAccepted() {
        val params = kotlin.io.path.createTempFile().toFile()
        params.deleteOnExit()
        params.writeText("n=2\nrate=0.001\nmethod=1\nmargin=10.0\nl1Flag=false\nnbatches=1\nnepoch=1\n")
        for (model in listOf(TransE(params.path), TransR(params.path))) {
            model.prepare(listOf("A", "B", "C"), listOf("r", "unused"), listOf(Triple("A", "B", "r")))
            assertEquals(mapOf("r" to 0, "unused" to 1), model.relation2id)
            model.run()
            val predictions = model.predictRelation0("A", "B")
            assertEquals(setOf("r", "unused"), predictions.keys)
            org.junit.Assert.assertTrue(predictions.values.all { it.isFinite() })
        }
    }
}
