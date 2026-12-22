package com.fujitsu.labs.transe.experiment

import com.fujitsu.labs.transe.ComplEx
import com.fujitsu.labs.transe.Embedding
import com.fujitsu.labs.transe.TransE
import com.fujitsu.labs.transe.TransH
import com.fujitsu.labs.transe.TransU
import com.fujitsu.labs.transe.TransUComplEx
import com.fujitsu.labs.transe.TransUTransH
import org.apache.commons.cli.DefaultParser
import org.apache.commons.cli.Option
import org.apache.commons.cli.Options
import org.apache.commons.cli.help.HelpFormatter
import java.io.File
import java.nio.file.Files
import java.util.Properties

private enum class PaperModel(val label: String, val complex: Boolean, val create: (String) -> Embedding) {
    TRANSE("TransE", false, ::TransE),
    TRANSH("TransH", false, ::TransH),
    TRANSU("TransU(TransE)", false, ::TransU),
    TRANSU_H("TransU(TransH)", false, ::TransUTransH),
    COMPLEX("ComplEx", true, ::ComplEx),
    TRANSU_COMPLEX("TransU(ComplEx)", true, ::TransUComplEx),
}

private data class Trial(val seed: Long, val result: EvaluationResult)

fun main(args: Array<String>) {
    val options =
        Options().apply {
            addOption("h", "help", false, "Show usage")
            addOption(Option.builder().longOpt("dataset").hasArg().desc("fb15k, speckled, or both (default: both)").get())
            addOption(Option.builder().longOpt("fb15k").hasArg().desc("FB15K split directory (default: data/FB15k)").get())
            addOption(Option.builder().longOpt("speckled").hasArg().desc("Turtle file (default: SpeckledBand.ttl)").get())
            addOption(
                Option.builder().longOpt("speckled-train-ratio").hasArg().desc(
                    "Shuffle and split SpeckledBand (e.g. 0.8; default: full graph)",
                ).get(),
            )
            addOption(Option.builder().longOpt("speckled-split-seed").hasArg().desc("SpeckledBand split seed (default: 0)").get())
            addOption(
                Option.builder().longOpt("models").hasArg().desc(
                    "Comma-separated models: TransE,TransH,TransU,TransUTransH,ComplEx,TransUComplEx",
                ).get(),
            )
            addOption(Option.builder().longOpt("epochs").hasArg().desc("Training cycles (default: 1000)").get())
            addOption(Option.builder().longOpt("trials").hasArg().desc("Trials per model (default: FB15K 10, SpeckledBand 1)").get())
            addOption(Option.builder().longOpt("dimension").hasArg().desc("Total real components (default: 200, even)").get())
            addOption(Option.builder().longOpt("seed").hasArg().desc("First trial seed (default: 0)").get())
            addOption(Option.builder().longOpt("max-test").hasArg().desc("Limit evaluation triples for a smoke run").get())
            addOption(Option.builder().longOpt("task").hasArg().desc("entity or relation prediction (default: entity)").get())
            addOption(Option.builder().longOpt("optimizer").hasArg().desc("adam or default (default: adam)").get())
            addOption(
                Option.builder().longOpt("output").hasArg().desc(
                    "New output directory (default: build/paper-experiments/<timestamp>)",
                ).get(),
            )
        }
    val command = DefaultParser().parse(options, args)
    if (command.hasOption("help")) {
        HelpFormatter.builder().get().printHelp("paperExperiment [OPTIONS]", null, options, null, false)
        return
    }
    require(command.args.isEmpty()) { "Unexpected positional arguments: ${command.args.joinToString()}" }
    val dataset = command.getOptionValue("dataset", "both")
    require(dataset in listOf("fb15k", "speckled", "both")) { "Unknown dataset: $dataset" }
    val epochs = command.getOptionValue("epochs", "1000").toInt()
    val dimension = command.getOptionValue("dimension", "200").toInt()
    val firstSeed = command.getOptionValue("seed", "0").toLong()
    val trialOverride = command.getOptionValue("trials")?.toInt()
    val limit = command.getOptionValue("max-test")?.toInt()
    val optimizer = command.getOptionValue("optimizer", "adam")
    val speckledTrainRatio = command.getOptionValue("speckled-train-ratio")?.toDouble()
    val speckledSplitSeed = command.getOptionValue("speckled-split-seed", "0").toLong()
    val task = command.getOptionValue("task", "entity")
    require(task in listOf("entity", "relation")) { "Unknown prediction task: $task" }
    require(epochs >= 0 && dimension >= 2 && dimension % 2 == 0)
    require(trialOverride == null || trialOverride > 0)
    require(limit == null || limit > 0)
    require(optimizer in listOf("adam", "default"))
    val modelNames =
        mapOf(
            "TransE" to PaperModel.TRANSE,
            "TransH" to PaperModel.TRANSH,
            "TransU" to PaperModel.TRANSU,
            "TransUTransH" to PaperModel.TRANSU_H,
            "ComplEx" to PaperModel.COMPLEX,
            "TransUComplEx" to PaperModel.TRANSU_COMPLEX,
        )
    val selected =
        command.getOptionValue("models")?.split(',')?.map {
            modelNames[it.trim()] ?: error("Unknown model: $it")
        }?.distinct()
    val datasets =
        buildList {
            if (dataset != "speckled") add(PaperDataset.fb15k(File(command.getOptionValue("fb15k", "data/FB15k"))))
            if (dataset != "fb15k") {
                add(
                    PaperDataset.speckled(
                        File(command.getOptionValue("speckled", "SpeckledBand.ttl")),
                        speckledTrainRatio,
                        speckledSplitSeed,
                    ),
                )
            }
        }
    val output = File(command.getOptionValue("output", "build/paper-experiments/${System.currentTimeMillis()}"))
    require(!output.exists()) { "Output path already exists: ${output.path}" }
    Files.createDirectories(output.toPath())
    output.resolve("datasets.csv").printWriter().use { writer ->
        writer.println("dataset,train,valid,test,evaluated_test,graph_entities,relations,entity_candidates,property_endpoint_triples")
        for (data in datasets) {
            writer.println(
                "${data.name},${data.train.size},${data.valid.size},${data.test.size}," +
                    "${minOf(limit ?: data.test.size, data.test.size)},${data.graphEntities.size}," +
                    "${data.relations.size},${data.entities.size},${data.propertyEndpointTriples}",
            )
        }
    }
    if (speckledTrainRatio != null && dataset != "fb15k") {
        val speckled = datasets.single { it.name == "SpeckledBand" }
        val trainingEntities = speckled.train.asSequence().flatMap { sequenceOf(it.first, it.second) }.toSet()
        val trainingRelations = speckled.train.map { it.third }.toSet()
        Properties().apply {
            setProperty("trainRatio", speckledTrainRatio.toString())
            setProperty("splitSeed", speckledSplitSeed.toString())
            setProperty("trainTriples", speckled.train.size.toString())
            setProperty("testTriples", speckled.test.size.toString())
            setProperty("testOnlyEntities", (speckled.graphEntities.toSet() - trainingEntities).size.toString())
            setProperty("testOnlyRelations", (speckled.relations.toSet() - trainingRelations).size.toString())
            setProperty(
                "testTriplesWithUnseenEndpoint",
                speckled.test.count { it.first !in trainingEntities || it.second !in trainingEntities }.toString(),
            )
            setProperty("testTriplesWithUnseenRelation", speckled.test.count { it.third !in trainingRelations }.toString())
            output.resolve("speckled-split.properties").outputStream().use { store(it, "SpeckledBand holdout split") }
        }
    }
    val header =
        "dataset,model,task,statistic,trial,seed,epochs,dimension,rate,optimizer,queries," +
            "mean_rank_raw,mean_rank_filtered,hits10_raw_percent,hits10_filtered_percent"
    output.resolve("trials.csv").printWriter().use { trialWriter ->
        output.resolve("summary.csv").printWriter().use { summaryWriter ->
            trialWriter.println(header)
            summaryWriter.println(header)
            for (data in datasets) {
                val fb15k = data.name == "FB15K"
                val models = selected ?: PaperModel.entries.filter { !fb15k || !it.complex }
                require(models.isNotEmpty())
                val trials = trialOverride ?: if (fb15k) 10 else 1
                val tests = if (limit == null) data.test else data.test.take(limit)
                println(
                    "${data.name}: train=${data.train.size}, valid=${data.valid.size}, test=${data.test.size}, " +
                        "entities=${data.graphEntities.size}, relations=${data.relations.size}, " +
                        "candidates=${data.entities.size}, evaluated=${tests.size}",
                )
                for (model in models) {
                    val rate = if (model.complex) 0.01 else 0.001
                    val results = mutableListOf<Trial>()
                    for (i in 0 until trials) {
                        val seed = Math.addExact(firstSeed, i.toLong())
                        println("${data.name} ${model.label} trial ${i + 1}/$trials seed=$seed")
                        val properties =
                            Properties().apply {
                                setProperty("n", (if (model.complex) dimension / 2 else dimension).toString())
                                setProperty("rate", rate.toString())
                                setProperty("nepoch", epochs.toString())
                                setProperty("optimizer", optimizer)
                                setProperty("seed", seed.toString())
                                setProperty("margin", "1.0")
                                setProperty("method", "0")
                                setProperty("l1Flag", "false")
                                setProperty("nbatches", "100")
                                setProperty("transh.constraintWeight", "0.25")
                                setProperty("transh.epsilon", "0.01")
                                setProperty("complex.regWeight", "0.001")
                                setProperty("complex.epsilon", "1e-8")
                                setProperty("complex.negativeRatio", "1")
                                setProperty("complex.validationInterval", "50")
                            }
                        val parameterFile = output.resolve("${data.name}-${model.name}-trial-${i + 1}.properties")
                        parameterFile.outputStream().use { properties.store(it, "TransU paper experiment") }
                        val embedding = model.create(parameterFile.path)
                        embedding.epochListener = { epoch, loss ->
                            if (epoch == 1 || epoch % 10 == 0 || epoch == epochs) {
                                println("  epoch $epoch/$epochs loss=$loss")
                            }
                        }
                        embedding.prepare(data.entities, data.relations, data.train).run()
                        println("  evaluating ${tests.size} triples")
                        val evaluation = LinkPredictionEvaluation(data.index(embedding, data.known), task == "relation")
                        val indexedTest = data.index(embedding, tests)
                        val result = evaluation.evaluate(embedding, indexedTest)
                        results.add(Trial(seed, result))
                        val prefix = "${data.name},${model.label},$task,trial,${i + 1},$seed,$epochs,$dimension,$rate,$optimizer"
                        trialWriter.println("$prefix,${result.csv()}")
                        trialWriter.flush()
                        println("  ${result.csv()}")
                    }
                    val average = averageMetrics(results.map { it.result })
                    val best = results.minBy { it.result.filtered.meanRank }
                    summaryWriter.println(
                        "${data.name},${model.label},$task,average,,,$epochs,$dimension,$rate,$optimizer,${average.csv()}",
                    )
                    summaryWriter.println(
                        "${data.name},${model.label},$task,best,${results.indexOf(best) + 1},${best.seed},$epochs,$dimension,$rate,$optimizer,${best.result.csv()}",
                    )
                    summaryWriter.flush()
                }
            }
        }
    }
    println("Results: ${output.absolutePath}")
}

private fun EvaluationResult.csv(): String = "${raw.queries},${raw.meanRank},${filtered.meanRank},${raw.hits10},${filtered.hits10}"

private fun averageMetrics(results: List<EvaluationResult>): EvaluationResult {
    fun average(metrics: List<RankMetrics>) =
        RankMetrics(metrics.first().queries, metrics.map { it.meanRank }.average(), metrics.map { it.hits10 }.average())
    return EvaluationResult(average(results.map { it.raw }), average(results.map { it.filtered }))
}
