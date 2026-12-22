package com.fujitsu.labs.transe

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertSame
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.io.IOException
import java.io.ObjectInputStream
import java.io.ObjectOutputStream

class TransUComplExTest {
    @get:Rule
    val temporaryFolder = TemporaryFolder()

    @Test
    fun sharedTrainingAndPersistence() {
        val params = temporaryFolder.newFile("params.properties")
        params.writeText(
            """
            n=3
            rate=0.01
            method=0
            margin=1.0
            l1Flag=false
            nbatches=100
            nepoch=20
            complex.regWeight=0.001
            complex.epsilon=1.0E-8
            """.trimIndent(),
        )
        val entities = listOf("A", "B", "r", "s")
        val relations = listOf("r", "s", "translation")
        val triples =
            listOf(
                Triple("A", "B", "r"),
                Triple("r", "s", "translation"),
                Triple("s", "s", "s"),
            )
        val model = TransUComplEx(params.path)
        model.prepare(entities, relations, triples).run()

        val predictions = model.predictTail0("A", "r")
        assertEquals(entities.toSet(), predictions.keys)
        assertTrue(predictions.values.all { it.isFinite() })
        assertEquals(entities.toSet(), model.predictHead0("translation", "s").keys)
        assertEquals(relations.toSet(), model.predictRelation0("r", "s").keys)

        val file = temporaryFolder.newFile("transu-complex.bin")
        model.saveVectors(file.path)
        assertSharedRows(file, model)
        val restored = TransUComplEx()
        restored.loadVectors(file.path)
        assertEquals(model.entity2id, restored.entity2id)
        assertEquals(model.relation2id, restored.relation2id)
        assertEquals(predictions, restored.predictTail0("A", "r"))
        assertEquals(model.predictHead0("translation", "s"), restored.predictHead0("translation", "s"))
        assertEquals(model.predictRelation0("r", "s"), restored.predictRelation0("r", "s"))
        restored.saveVectors(file.path)
        assertSharedRows(file, restored)
        assertThrows(IOException::class.java) { ComplEx().loadVectors(file.path) }
        assertThrows(IOException::class.java) { TransR().loadVectors(file.path) }

        // The training graph may have no possible negative triple.
        val dense = TransUComplEx(params.path)
        dense.prepare(listOf("r"), listOf("r"), listOf(Triple("r", "r", "r"))).run()
        assertTrue(dense.predictTail0("r", "r").getValue("r").isFinite())
    }

    @Test
    fun sharedGradientIsSummedBeforeAdaGradUpdate() {
        val params = temporaryFolder.newFile("gradient.properties")
        params.writeText(
            """
            n=1
            rate=0.1
            method=0
            margin=1.0
            l1Flag=false
            nbatches=1
            nepoch=1
            complex.regWeight=0.0
            complex.epsilon=1.0E-8
            """.trimIndent(),
        )
        val model =
            object : ComplEx(params.path) {
                override fun initializeTrainingEntities(): Array<DoubleArray> {
                    entityVec[0] = doubleArrayOf(1.0, 2.0)
                    entityVec[1] = doubleArrayOf(0.0, 0.0)
                    return shareTrainingVectors(entityVec, relationVec, entity2id, id2relation)
                }
            }
        model.prepare(listOf("r", "zero"), listOf("r"), listOf(Triple("r", "r", "r"))).run()

        // For the shared parameter z=x+iy, Re(z*z*conj(z))=x*(x*x+y*y).
        // At (1,2), the gradient of the score is (7,4). The negative triple
        // contains the zero vector, so its gradient for z is zero.
        val lossDerivative = -1.0 / (1.0 + Math.exp(5.0))
        val gradients = doubleArrayOf(7.0 * lossDerivative, 4.0 * lossDerivative)
        for (i in gradients.indices) {
            val gradient = gradients[i]
            val expected = (i + 1).toDouble() - 0.1 * gradient / Math.sqrt(gradient * gradient + 1e-8)
            assertEquals(expected, model.entityVec[0][i], 1e-12)
        }
    }

    @Test
    fun complexScoreAndSharedVectorValidation() {
        val file = temporaryFolder.newFile("known.bin")
        // h=r=1+2i, t=3+4i. Re((1+2i)^2 * (3-4i)) = 7.
        writeModel(file, doubleArrayOf(1.0, 2.0))
        val model = TransUComplEx()
        model.loadVectors(file.path)
        assertEquals(-7.0, model.predictTail0("r", "r").getValue("t"), 0.0)
        assertEquals(-7.0, model.predictHead0("r", "t").getValue("r"), 0.0)
        assertEquals(-7.0, model.predictRelation0("r", "t").getValue("r"), 0.0)
        assertTrue(model.classify("r", "r", "t", 6.0))
        assertFalse(model.classify("r", "r", "t", 7.0))

        writeModel(file, doubleArrayOf(1.0, 3.0))
        assertThrows(IOException::class.java) { model.loadVectors(file.path) }
        assertEquals(-7.0, model.predictTail0("r", "r").getValue("t"), 0.0)
        writeModel(file, doubleArrayOf(1.0, 2.0), "TransU:1")
        assertThrows(IOException::class.java) { model.loadVectors(file.path) }
        assertEquals(-7.0, model.predictTail0("r", "r").getValue("t"), 0.0)
    }

    @Test
    fun densePositiveIsLearnedWithDefaultBatchCount() {
        val params = temporaryFolder.newFile("dense.properties")
        params.writeText("n=1\nrate=0.1\nmethod=0\nmargin=1.0\nl1Flag=false\nnbatches=100\nnepoch=1\ncomplex.regWeight=0.0\n")
        for (shared in listOf(false, true)) {
            val model =
                object : ComplEx(params.path) {
                    override fun initializeTrainingEntities(): Array<DoubleArray> {
                        entityVec[0] = doubleArrayOf(1.0, 2.0)
                        relationVec[0] = doubleArrayOf(1.0, 2.0)
                        return if (shared) shareTrainingVectors(entityVec, relationVec, entity2id, id2relation) else entityVec
                    }
                }
            model.prepare(listOf("r"), listOf("r"), listOf(Triple("r", "r", "r"))).run()
            assertTrue(model.predictTail0("r", "r").getValue("r") < -5.0)
        }
    }

    private fun assertSharedRows(
        file: File,
        model: TransUComplEx,
    ) {
        ObjectInputStream(file.inputStream()).use { input ->
            val entities = input.readObject() as Array<*>
            val relations = input.readObject() as Array<*>
            for (name in listOf("r", "s")) {
                assertSame(entities[model.entity2id.getValue(name)], relations[model.relation2id.getValue(name)])
            }
        }
    }

    private fun writeModel(
        file: File,
        relation: DoubleArray,
        format: String = "TransUComplEx:1",
    ) {
        ObjectOutputStream(file.outputStream()).use { output ->
            output.writeObject(arrayOf(doubleArrayOf(1.0, 2.0), doubleArrayOf(3.0, 4.0)))
            output.writeObject(arrayOf(relation))
            output.writeObject(mapOf(0 to "r", 1 to "t"))
            output.writeObject(mapOf(0 to "r"))
            output.writeObject(format)
        }
    }
}
