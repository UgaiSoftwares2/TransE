package com.fujitsu.labs.transe

import org.junit.Assert.assertEquals
import org.junit.Test

class UnusedRelationTest {
    @Test
    fun unusedRelationsAreAccepted() {
        for (model in listOf(TransE(), TransR())) {
            model.prepare(listOf("A", "B", "C"), listOf("r", "unused"), listOf(Triple("A", "B", "r")))
            assertEquals(mapOf("r" to 0, "unused" to 1), model.relation2id)
            model.run()
            assertEquals(setOf("r", "unused"), model.predictRelation0("A", "B").keys)
        }
    }
}
