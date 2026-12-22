package com.fujitsu.labs.transe

import org.junit.Assert.assertEquals
import org.junit.Test

class TransEGradientTest {
    @Test
    fun gradientsUseSameParameters() {
        val params = kotlin.io.path.createTempFile().toFile()
        params.deleteOnExit()
        params.writeText("n=2\nrate=0.001\nmethod=0\nmargin=10.0\nl1Flag=false\nnbatches=100\nnepoch=1\n")
        val model = TransE(params.path)
        val entities = arrayOf(doubleArrayOf(0.0, 0.0), doubleArrayOf(1.0, 0.0), doubleArrayOf(0.001, 0.0))
        val relations = arrayOf(doubleArrayOf(0.0, 0.0))
        model.entityVec = entities
        Embedding::class.java.getDeclaredField("relationVec").apply { isAccessible = true }.set(model, relations)
        TransE::class.java.getDeclaredField("entityTmp").apply { isAccessible = true }.set(model, entities.clone())
        TransE::class.java.getDeclaredField("relationTmp").apply { isAccessible = true }.set(model, relations.clone())
        val gradient = TransE::class.java.declaredMethods.single { it.name == "gradient" }
        gradient.isAccessible = true
        gradient.invoke(model, 0, 1, 0, 0, 2, 0)
        assertEquals(0.001998, relations[0][0], 1e-12)
    }

    @Test
    fun selfLoopAndZeroResidualCancelSharedUpdates() {
        val params = kotlin.io.path.createTempFile().toFile()
        params.deleteOnExit()
        params.writeText("n=1\nrate=0.1\nmethod=0\nmargin=10.0\nl1Flag=true\nnbatches=1\nnepoch=1\n")
        val model = TransE(params.path)
        val entities = arrayOf(doubleArrayOf(0.0), doubleArrayOf(1.0))
        val relations = arrayOf(doubleArrayOf(1.0))
        model.entityVec = entities
        Embedding::class.java.getDeclaredField("relationVec").apply { isAccessible = true }.set(model, relations)
        TransE::class.java.getDeclaredField("entityTmp").apply { isAccessible = true }.set(model, entities.clone())
        TransE::class.java.getDeclaredField("relationTmp").apply { isAccessible = true }.set(model, relations.clone())
        val gradient = TransE::class.java.declaredMethods.single { it.name == "gradient" }.apply { isAccessible = true }
        gradient.invoke(model, 0, 0, 0, 0, 1, 0)
        assertEquals(0.0, entities[0][0], 1e-12)
        assertEquals(1.0, entities[1][0], 1e-12)
        assertEquals(0.9, relations[0][0], 1e-12)
    }
}
