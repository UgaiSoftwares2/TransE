package com.fujitsu.labs.transe

import org.junit.Assert.assertTrue
import org.junit.Test

class SmallGraphTrainingTest {
    @Test
    fun smallGraphsPerformUpdates() {
        val params = kotlin.io.path.createTempFile().toFile()
        params.deleteOnExit()
        params.writeText("n=2\nrate=0.001\nmethod=0\nmargin=10.0\nl1Flag=false\nnbatches=100\nnepoch=1\n")
        for (model in listOf(TransE(params.path), TransR(params.path), ComplEx(params.path))) {
            model.prepare(listOf("A", "B", "C"), listOf("r"), listOf(Triple("A", "B", "r"))).run()
            val loss = Embedding::class.java.getDeclaredField("res").apply { isAccessible = true }.getDouble(model)
            assertTrue("Expected training loss for " + model.javaClass.simpleName, loss > 0.0)
        }
    }

    @Test
    fun remainderIsAllocatedAcrossBatches() {
        val params = kotlin.io.path.createTempFile().toFile()
        params.deleteOnExit()
        params.writeText("n=2\nrate=0.001\nmethod=0\nmargin=10.0\nl1Flag=false\nnbatches=2\nnepoch=1\n")
        for (model in listOf(TransE(params.path), TransR(params.path), ComplEx(params.path))) {
            model.prepare(listOf("A", "B", "C"), listOf("r"), List(5) { Triple("A", "B", "r") })
            org.junit.Assert.assertEquals(listOf(3, 2), (0..1).map { model.samplesInBatch(it) })
        }
    }
}
