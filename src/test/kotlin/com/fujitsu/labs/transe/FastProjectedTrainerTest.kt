package com.fujitsu.labs.transe

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.Rule
import org.junit.rules.TemporaryFolder
import kotlin.math.sqrt

class FastProjectedTrainerTest {
    @get:Rule
    val folder = TemporaryFolder()

    @Test(timeout = 10000)
    fun projectedModelsTrainWithPrivateWorkerScratchAndRespectModelShapes() {
        val triples =
            listOf(
                FastTransXTrainer.TrainingTriple(0, 0, 1),
                FastTransXTrainer.TrainingTriple(0, 0, 2),
                FastTransXTrainer.TrainingTriple(1, 1, 2),
            )
        for (kind in FastProjectedTrainer.Model.entries) {
            val model = FastProjectedTrainer(kind, 3, 2, triples, 4, 4, 0.01, 1.0, true)
            val losses = mutableListOf<Double>()
            model.run(5, 10, 8) { _, loss -> losses.add(loss) }
            assertEquals(5, losses.size)
            assertTrue(losses.all(Double::isFinite))
            assertEquals(3, model.entityVectors().size)
            assertEquals(2, model.relationVectors().size)
            assertTrue((model.entityVectors() + model.relationVectors()).all { row -> row.size == 4 && row.all(Double::isFinite) })
            when (kind) {
                FastProjectedTrainer.Model.TRANSD -> {
                    assertTrue((model.entityProjectionVectors() + model.relationProjectionVectors()).all { row -> row.all(Double::isFinite) })
                }
                FastProjectedTrainer.Model.TRANSH -> {
                    for (normal in model.relationProjectionVectors()) {
                        assertEquals(1.0, sqrt(normal.sumOf { it * it }), 1e-5)
                    }
                }
                FastProjectedTrainer.Model.TRANSR -> {
                    assertTrue(model.relationMatrices().all { matrix -> matrix.size == 4 && matrix.all { row -> row.size == 4 && row.all(Double::isFinite) } })
                }
            }
        }
    }

    @Test
    fun projectedModelUpdatesUseBatchSnapshotUntilBatchFinishes() {
        for (kind in FastProjectedTrainer.Model.entries) {
            val model = FastProjectedTrainer(kind, 3, 1, listOf(FastTransXTrainer.TrainingTriple(0, 0, 1)), 2, 2, 0.01, 10.0, false)
            model.run(0, 1, 1) { _, _ -> error("Unexpected epoch") }
            val before = model.entityVectors()
            val relations = model.relationVectors()
            val scratch = FloatArray(8)
            assertTrue(model.update(0, 0, 1, 2, true, scratch).isFinite())
            for (i in before.indices) assertArrayEquals(before[i], model.entityVectors()[i], 0.0)
            for (i in relations.indices) assertArrayEquals(relations[i], model.relationVectors()[i], 0.0)
            FastProjectedTrainer::class.java.getDeclaredMethod("finishBatch").apply { isAccessible = true }.invoke(model)
            assertTrue(before.indices.any { !before[it].contentEquals(model.entityVectors()[it]) })
        }
    }
    @Test
    fun projectedUpdatesFollowReferenceSignsAndSnapshotValues() {
        for (kind in FastProjectedTrainer.Model.entries) {
            val model = FastProjectedTrainer(kind, 3, 1, listOf(FastTransXTrainer.TrainingTriple(0, 0, 1)), 2, 2, 0.1, 1.0, false)
            model.run(0, 1, 1) { _, _ -> error("Unexpected epoch") }
            val entities = floatArrayOf(0.2f, 0.1f, 0.4f, 0.1f, 0.1f, 0.1f)
            val relations = floatArrayOf(0.1f, 0.0f)
            val projection = when (kind) {
                FastProjectedTrainer.Model.TRANSD -> floatArrayOf(0.0f, 0.0f)
                FastProjectedTrainer.Model.TRANSH -> floatArrayOf(0.0f, 1.0f)
                FastProjectedTrainer.Model.TRANSR -> floatArrayOf(1.0f, 0.0f, 0.0f, 1.0f)
            }
            FastTransXTrainer::class.java.getDeclaredField("entities").apply { isAccessible = true }.set(model, entities.copyOf())
            FastTransXTrainer::class.java.getDeclaredField("translations").apply { isAccessible = true }.set(model, relations.copyOf())
            val fields =
                mapOf(
                    "updatedEntities" to entities,
                    "updatedRelations" to relations,
                    "relationProjection" to projection,
                    "updatedRelationProjection" to projection,
                    "entityProjection" to FloatArray(if (kind == FastProjectedTrainer.Model.TRANSD) entities.size else 0),
                    "updatedEntityProjection" to FloatArray(if (kind == FastProjectedTrainer.Model.TRANSD) entities.size else 0),
                )
            for ((name, vector) in fields) {
                FastProjectedTrainer::class.java.getDeclaredField(name).apply { isAccessible = true }.set(model, vector.copyOf())
            }
            assertEquals(0.9, model.update(0, 0, 1, 2, true, FloatArray(8)), 1e-6)
            FastProjectedTrainer::class.java.getDeclaredMethod("finishBatch").apply { isAccessible = true }.invoke(model)
            assertArrayEquals(doubleArrayOf(0.4, 0.1), model.entityVectors()[0], 1e-6)
            assertArrayEquals(doubleArrayOf(0.3, 0.2), model.entityVectors()[1], 1e-6)
            assertArrayEquals(doubleArrayOf(0.0, 0.0), model.entityVectors()[2], 1e-6)
            assertArrayEquals(doubleArrayOf(0.3, 0.0), model.relationVectors()[0], 1e-6)
        }
    }

    @Test
    fun existingVectorFormatsRestoreAllProjectedPredictionScores() {
        val params = folder.newFile("params.properties")
        params.writeText("n=4\nrate=0.01\nmargin=1.0\nmethod=0\nl1Flag=true\nnbatches=2\nnepoch=3\nthreads=2\n")
        val factories: List<(String) -> Embedding> = listOf(::TransD, ::TransH, ::TransR)
        for (factory in factories) {
            val model = factory(params.path)
            model.prepare(listOf("A", "B", "C"), listOf("r"), listOf(Triple("A", "B", "r"), Triple("B", "C", "r"))).run()
            val file = folder.newFile()
            model.saveVectors(file.path)
            val restored = factory(params.path)
            restored.loadVectors(file.path)
            assertEquals(model.predictTail0("A", "r"), restored.predictTail0("A", "r"))
            assertEquals(model.predictHead0("r", "B"), restored.predictHead0("r", "B"))
            assertEquals(model.predictRelation0("A", "B"), restored.predictRelation0("A", "B"))
        }
    }
}
