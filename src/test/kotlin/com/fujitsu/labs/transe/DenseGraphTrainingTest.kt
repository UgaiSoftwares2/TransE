package com.fujitsu.labs.transe

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class DenseGraphTrainingTest {
    @Test(timeout = 5000)
    fun fullyKnownGraphTerminates() {
        val params = kotlin.io.path.createTempFile().toFile()
        params.deleteOnExit()
        params.writeText("n=2\nrate=0.001\nmethod=0\nmargin=10.0\nl1Flag=false\nnbatches=1\nnepoch=1\n")
        for (model in listOf(TransE(params.path), TransR(params.path), ComplEx(params.path))) {
            model.prepare(listOf("A"), listOf("r"), listOf(Triple("A", "A", "r"))).run()
            assertEquals(setOf("A"), model.predictTail0("A", "r").keys)
        }
    }

    @Test
    fun oppositeSideOffersNegativeCandidate() {
        val model = TransE()
        model.prepare(listOf("A", "B"), listOf("r"), listOf(Triple("A", "A", "r"), Triple("A", "B", "r")))
        assertEquals(1 to false, model.sampleNegative(0, 0, 0, true))
    }

    @Test
    fun denseGraphSamplesValidCandidatesUniformly() {
        val model = TransE()
        val entities = (0 until 1000).map(Int::toString)
        model.prepare(entities, listOf("r"), entities.drop(2).map { Triple(it, "999", "r") })
        val counts = IntArray(2)
        repeat(2000) {
            val (candidate, corruptTail) = requireNotNull(model.sampleNegative(999, 999, 0, false))
            assertTrue(!corruptTail)
            assertTrue(candidate in counts.indices)
            counts[candidate]++
        }
        assertTrue("Candidate counts: ${counts.toList()}", counts.all { it in 800..1200 })
    }
}
