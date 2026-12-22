package com.fujitsu.labs.transe

import org.junit.Assert.assertEquals
import org.junit.Assert.assertSame
import org.junit.Test
import java.io.File
import java.io.ObjectInputStream

class TransUTest {
    @Test
    fun sharedVectorsAndRoleSpecificCandidates() {
        val entities = listOf("A", "B", "r", "s")
        val relations = listOf("r", "s", "translation")
        val triples = listOf(
            Triple("A", "B", "r"),
            Triple("r", "s", "translation"),
            Triple("s", "B", "s"),
        )
        val model = TransU()
        model.prepare(entities, relations, triples).run()

        val file = File.createTempFile("transu", ".bin")
        try {
            model.saveVectors(file.path)
            ObjectInputStream(file.inputStream()).use {
                val entityVectors = it.readObject() as Array<*>
                val relationVectors = it.readObject() as Array<*>
                assertSame(entityVectors[model.entity2id.getValue("r")], relationVectors[model.relation2id.getValue("r")])
                assertSame(entityVectors[model.entity2id.getValue("s")], relationVectors[model.relation2id.getValue("s")])
            }

            val restored = TransU()
            restored.loadVectors(file.path)
            assertEquals(entities.toSet(), restored.predictTail0("A", "r").keys)
            assertEquals(entities.toSet(), restored.predictHead0("translation", "s").keys)
            assertEquals(relations.toSet(), restored.predictRelation0("r", "s").keys)
            assertEquals(model.predictTail0("A", "r"), restored.predictTail0("A", "r"))
            assertEquals(model.entity2id, restored.entity2id)
            assertEquals(model.relation2id, restored.relation2id)
        } finally {
            file.delete()
        }
    }
}
