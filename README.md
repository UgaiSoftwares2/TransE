# Reproducing the TransU Experiments

The `paperExperiment` Gradle task runs the evaluations described in [Section 4 of the TransU paper](https://arxiv.org/abs/2504.02889).

| Dataset | Training and evaluation data | Models | Trials per model |
| --- | --- | --- | --- |
| FB15K | 483,142 training, 50,000 validation, and 59,071 test triples | TransE, TransH, TransU (TransE), TransU (TransH) | 10 |
| SpeckledBand (called Speckled String in the paper) | All 4,342 triples from the official KGRC-RDF `SpeckledBand.ttl` for both training and evaluation | The four FB15K models plus ComplEx and TransU (ComplEx) | 1 |

## Datasets and evaluation protocol

**FB15K** uses only the training split for training. Filtered evaluation ranks triples from the test split and treats the union of the training, validation, and test splits as known triples. There are 14,951 entity candidates and 1,345 predicate candidates.

**SpeckledBand** uses the full graph for both training and evaluation by default, following the paper. Set `--speckled-train-ratio 0.8` to sort the triples, shuffle them with a fixed random seed, and split them into 80% training and 20% test data. Both protocols draw candidates from the full graph. The union of 2,234 entities and 43 predicates gives 2,243 head and tail candidates. Predicate prediction uses the 43 predicates.

In the bundled RDF graph, 68 triples have a head or tail identifier that also appears as one of the 43 predicates. The paper reports 436 such triples. The experiment records the count from the bundled data in `datasets.csv`.

## Data preparation

### FB15K

Obtain the original FB15K files `train.txt`, `valid.txt`, and `test.txt` with tab-separated head, relation, and tail columns. The commands below download the [public KnowledgeGraphEmbedding dataset](https://github.com/DeepGraphLearning/KnowledgeGraphEmbedding/tree/2e440e0f9c687314d5ff67ead68ce985dc446e3a/data/FB15k) from a pinned commit.

```bash
mkdir -p data/FB15k
for split in train valid test; do
  curl --fail --location --retry 2 \
    "https://raw.githubusercontent.com/DeepGraphLearning/KnowledgeGraphEmbedding/2e440e0f9c687314d5ff67ead68ce985dc446e3a/data/FB15k/$split.txt" \
    -o "data/FB15k/$split.txt" || exit 1
done
wc -l data/FB15k/*.txt
```

The loader also accepts the original archive filenames `freebase_mtr100_mte100-{train,valid,test}.txt`.

### SpeckledBand

The bundled `SpeckledBand.ttl` matches the [official KGRC-RDF SpeckledBand dataset](https://github.com/KnowledgeGraphJapan/KGRC-RDF/blob/d62328bd166d8b1eafde529a61ee025775ce9a64/SpeckledBand/SpeckledBand.ttl) byte for byte at the linked commit. To download it again and verify the checksum, run the following commands.

```bash
curl --fail --location --retry 2 \
  "https://raw.githubusercontent.com/KnowledgeGraphJapan/KGRC-RDF/d62328bd166d8b1eafde529a61ee025775ce9a64/SpeckledBand/SpeckledBand.ttl" \
  -o SpeckledBand.ttl
printf '%s  %s\n' c566ff5ee9764a469b1f74e77b344876eec71fa8c9d1296200e9c6c20a5f8908 SpeckledBand.ttl | sha256sum --check
```

The default experiment reads the bundled file. Use `--speckled <file-path>` if the official dataset is stored elsewhere.

## Default experiment settings

The defaults follow the paper and use 200 real components (100 real and 100 imaginary components for ComplEx variants), a learning rate of 0.001 (0.01 for ComplEx variants), 1,000 epochs, and Adam. Adam tracks first and second moments and a step count for each updated embedding row, then applies the summed gradient for shared parameters. It uses β₁ = 0.9, β₂ = 0.999, and ε = 10⁻⁸. With `--optimizer default`, TransE and TransH variants use SGD and ComplEx variants use AdaGrad.

The paper leaves several details unspecified, including the distance function, negative sampling, batch partitioning, Adam implementation details, random seeds, the criterion for selecting the best trial, and whether Table 2 reports Raw or Filtered metrics. The experiment uses L2 distance for TransE and TransU (TransE), squared L2 distance for TransH and TransU (TransH), a margin of 1.0, uniform negative sampling, `nbatches=100`, per-row Adam, and average ranks for ties. All models sum gradients within each mini-batch. ComplEx variants generate one negative example per positive example. The experiment reports both Raw and Filtered metrics for Table 2.

The experiment uses the initialization, losses, and constraints implemented in this repository, so measured scores can differ from the paper's results. The paper also includes reference scores from prior work. The task reports scores measured with the models in this repository.

## Running the experiments

Use JDK 21 and run the included Gradle Wrapper from the repository root.

```bash
# Table 1 (4 models, 10 trials each)
./gradlew paperExperiment --args="--dataset fb15k --fb15k data/FB15k"

# Table 2 (6 models, bundled dataset)
./gradlew paperExperiment --args="--dataset speckled"

# SpeckledBand shuffled split (80% training, 20% test, split seed 0)
./gradlew paperExperiment --args="--dataset speckled --speckled-train-ratio 0.8 --speckled-split-seed 0"

# Both experiments
./gradlew paperExperiment

# Quick run (all models, 1 epoch, 20 real components, first 100 evaluation triples)
./gradlew paperExperiment --args="--dataset speckled --epochs 1 --dimension 20 --max-test 100"

# List available options
./gradlew paperExperiment --args="--help"
```

Use `--models TransU,TransUTransH` to select models. Set `--trials`, `--seed`, `--epochs`, and `--dimension` to change the trial settings. The dimension must be an even integer of at least 2. ComplEx variants use half that value as their complex dimension.

Use `--task relation` for predicate prediction. The default `--task entity` evaluates head and tail prediction for each triple. The full FB15K experiment trains 40 models for 1,000 epochs each and ranks all candidates, so it can take a long time.

## Metrics and output

- Mean Rank is the average one-based rank of the correct answers. Hits@10 is the percentage of correct answers ranked in the top 10.
- Raw evaluation ranks all candidates. Filtered evaluation removes candidates that form other known triples and keeps the correct answer. Ties receive their average rank.
- Use `--output` to specify a new output directory. The default is `build/paper-experiments/<timestamp>`.
- `datasets.csv` records dataset and candidate counts, `trials.csv` records scores for each trial, and `summary.csv` reports trial averages and the trial with the lowest Filtered Mean Rank (Best).
- Each trial's `.properties` file records the training settings and random seed. The seed increments by one per trial and starts at 0 by default.
- When SpeckledBand is split, `speckled-split.properties` records the split settings and counts of identifiers unseen during training.

## Results

Each model ran once for 1,000 epochs with training seed 0. All evaluation triples were used for both head and tail prediction. Lower Mean Rank (MR) and higher Hits@10 are better.

### FB15K (Table 1)

The run at commit `51ce203` evaluated 59,071 test triples (118,142 queries). The paper values come from the Base and TransU Avg rows in Table 1. The paper's TransU averages are based on 10 trials.

| Model | Paper MR Raw | Paper MR Filtered | Paper Hits@10 Raw (%) | Paper Hits@10 Filtered (%) | MR Raw | MR Filtered | Hits@10 Raw (%) | Hits@10 Filtered (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TransE | 244 | 132 | 32.6 | 46.1 | 307.129 | 212.257 | 29.91 | 39.02 |
| TransH | 202 | 84 | 42.3 | 54.4 | 277.968 | 135.962 | 42.45 | 57.09 |
| TransU (TransE) | 260 | 30.3 | 42.3 | 52.0 | 381.348 | 288.199 | 25.70 | 33.79 |
| TransU (TransH) | 220 | 48.3 | 66.6 | 70.8 | 194.885 | 66.065 | 47.71 | 66.22 |

With vector sharing, TransH's Filtered MR fell from 135.962 to 66.065 and its Filtered Hits@10 rose from 57.09% to 66.22%. Both metrics worsened with vector sharing for TransE.

### SpeckledBand (Table 2)

The run at commit `51ce203` used all 4,342 triples for both training and evaluation, for a total of 8,684 queries. Table 2 does not specify whether the results are Raw or Filtered, so both are reported for the rerun.

| Model | Paper MR | Paper Hits@10 (%) | MR Raw | MR Filtered | Hits@10 Raw (%) | Hits@10 Filtered (%) |
|---|---:|---:|---:|---:|---:|---:|
| TransE | 2.10 | 89 | 18.159 | 4.316 | 83.10 | 96.72 |
| TransH | 2.02 | 84 | 16.559 | 2.715 | 82.77 | 97.52 |
| ComplEx | 1.47 | 92 | 14.894 | 1.050 | 85.48 | 99.99 |
| TransU (TransE) | 2.00 | 74 | 18.691 | 4.848 | 82.55 | 94.10 |
| TransU (TransH) | 1.98 | 82 | 16.286 | 2.442 | 84.80 | 99.79 |
| TransU (ComplEx) | 1.42 | 92 | 14.924 | 1.081 | 85.41 | 99.99 |

Vector sharing improved both Filtered MR and Filtered Hits@10 for TransH. ComplEx achieved the lowest Filtered MR in this run, at 1.050.

### SpeckledBand 80:20 holdout

This additional experiment ran at commit `ffd6651`. Split seed 0 produced 3,473 training triples and 869 test triples. Evaluation used 1,738 queries from the test split.

| Model | MR Raw | MR Filtered | Hits@10 Raw (%) | Hits@10 Filtered (%) |
|---|---:|---:|---:|---:|
| TransE | 226.055 | 202.759 | 27.56 | 33.77 |
| TransH | 446.246 | 422.437 | 21.58 | 22.96 |
| ComplEx | 578.685 | 554.845 | 12.89 | 15.94 |
| TransU (TransE) | 219.010 | 196.682 | 24.91 | 30.67 |
| TransU (TransH) | 362.262 | 338.434 | 13.92 | 18.01 |
| TransU (ComplEx) | 564.869 | 541.036 | 8.11 | 10.64 |

With vector sharing, Filtered MR and Filtered Hits@10 both decreased for all three model families. Each condition ran once, so the experiments did not assess variation across trials or statistical significance.

The measured results and training settings are in [experiments/paper-results/](experiments/paper-results/). See the [FB15K and SpeckledBand comparison with the paper](experiments/paper-results/paper-51ce203-rerun/comparison-with-paper.md), the [holdout experiment report](experiments/paper-results/speckled-80-20-seed0-ffd6651/report.md), and the [initial full evaluation](experiments/paper-results/comparison-with-paper.md) for details.

For general usage, see the [README on the TransU branch](https://github.com/UgaiSoftwares2/TransE/blob/TransU/README.md).
