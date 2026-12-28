# TransE / TransU

This repository is the reference implementation of TransU, proposed by Takanori Ugai in [Embedding Method for Knowledge Graph with Densely Defined Ontology](https://arxiv.org/abs/2504.02889).

The [Paper](https://github.com/UgaiSoftwares2/TransE/tree/Paper) branch provides the environment for reproducing the experiments reported in the paper.

The Kotlin implementation embeds RDF knowledge graphs in a vector space and predicts a missing subject (head), predicate (relation), or object (tail).

## Build

Use JDK 21 and the included Gradle Wrapper. Run `./gradlew test` to compile and run the tests.

When the repository directory is named `TransE`, `./gradlew shadowJar` produces `build/libs/TransE-all.jar`. Jena initialization fails when loading RDF graphs from the current bundled JAR, so use `./gradlew run` to launch the CLI.

## Command-line usage

Prepare the [input graph](#input-graph) and [query](#query) below to train the model and make predictions in one command.

```bash
./gradlew run --args="-e TransU graph.ttl query.csv"
```

### Input graph

Save the following Turtle graph as `graph.ttl`.

```turtle
@prefix ex: <http://example.org/> .

ex:Alice ex:birthplace ex:Spain .
ex:Bob ex:placeOfBirth ex:Spain .
ex:birthplace ex:translation ex:placeOfBirth .
```

Turtle is the default format. For CSV or TSV, specify `-r CSV` or `-r TSV` and list the subject, predicate, and object in that order without a header. The loader treats all CSV and TSV fields as IRIs. It prefixes relative identifiers with `http://ex.com/` and rejects invalid identifiers, such as those containing unescaped spaces.

### Query

Queries use headerless CSV in subject, predicate, object order regardless of the graph input format. Save the following query as `query.csv`. It looks for Bob's birthplace using `birthplace`. The candidates returned depend on the trained embeddings and the score threshold.

```csv
http://example.org/Bob,http://example.org/birthplace,??PLACE(0.5)
```

- `??PLACE(0.5)` is an embedding prediction variable. Each prediction row must contain one prediction variable in the subject, predicate, or object position and constants in the other two positions.
- The value in parentheses is an exclusive score threshold. The default is `0.0`. See [Supported models](#supported-models) for the scoring rules.
- Rows without a prediction variable can use ordinary SPARQL variables such as `?PLACE`. Use the same variable name in prediction rows and ordinary rows to join them in SPARQL.

The CLI adds the predicted triples from each row to a copy of the graph, then prints the results of the SPARQL query generated from the CSV along with the prediction scores. When a prediction variable appears in multiple rows, the score output lists the union of their candidates and retains the lowest score for each duplicate. SPARQL joins may filter some of those candidates out of the query results.

### Saving and loading trained vectors

```bash
./gradlew run --args="-e TransU -s transu.bin graph.ttl"
./gradlew run --args="-e TransU -l transu.bin graph.ttl query.csv"
```

The `-s` option trains and saves a model, so the query file is optional. When predicting with `-l`, provide both the graph and the query. Select the same model when saving and loading. If you changed `l1Flag` when training a TransE or TransR variant, use the same value when loading it.

The implementation preserves RDF IRIs and saves literals and blank nodes using N-Triples identifiers. If literal or blank node identifiers in an older model no longer match, retrain from the original RDF. Blank node identifiers depend on parsing order. Use the same RDF source as you used for training and retrain if the blank node structure or order changes. For older CSV or TSV models that stored short identifiers directly, load the original data with the current loader and retrain with `-s`.

### Options

| Option | Description |
| --- | --- |
| `-e` | Embedding model. See [Supported models](#supported-models). |
| `-r` | Input format (TURTLE, N-TRIPLES, N3, RDF/XML, CSV, TSV). |
| `-p` | Training parameter file. |
| `-v` | Validation graph for training TransE, TransU, ComplEx, or TransUComplEx. Use the same format as the training graph. This option is incompatible with `-l`. |
| `-s` | File to save trained vectors to. |
| `-l` | File to load trained vectors from. |
| `-h` | Help. |

## Supported models

| Base model | TransU variant | Score |
| --- | --- | --- |
| `-e TransE` (default) | `-e TransU` | Translation residual measured by the L1 norm when `l1Flag=true` and the L2 norm when `false`. |
| `-e TransH` | `-e TransUTransH` | Squared L2 norm after projection onto the relation-specific hyperplane. |
| `-e TransR` | `-e TransUTransR` | Residual after projection into relation space, measured by the L1 norm when `l1Flag=true` and the squared L2 norm when `false`. |
| `-e ComplEx` | `-e TransUComplEx` | Negative real part of the trilinear product of the complex vectors. |

Lower prediction scores rank higher for all models. The TransH scores above apply to newly trained models. For older TransUTransH files, see [TransH and TransUTransH](#transh-and-transutransh).

## Vector sharing in TransU

TransU shares embeddings between entities and predicates while retaining the base model's scoring function. Let $E$ be the set of subjects and objects and $R$ the set of predicates. During training, TransU assigns one embedding to each identifier in $E \cup R$.

The TransE-based `-e TransU` assigns a real vector $v_x \in \mathbb{R}^n$ to each identifier $x$. For each positive triple $(h,r,t)$, training encourages the following relationship.

$$
v_h + v_r \approx v_t
$$

In RDF, a predicate can also appear as a subject or object. The [input example](#input-graph) uses `ex:translation` to relate `ex:birthplace` to `ex:placeOfBirth`. TransU uses the same vector for a predicate when it appears as an entity, allowing relationships between predicates to influence the learned embeddings.

- Negative sampling replaces the subject or object with an identifier from $E \cup R$.
- Prediction uses $E$ for subject and object candidates and $R$ for predicate candidates, based on the roles in the input graph.

## Kotlin API

```kotlin
import com.fujitsu.labs.transe.LoadRDF
import com.fujitsu.labs.transe.TransU

val graph = LoadRDF("graph.ttl")
val model = TransU()
model.prepare(graph.entities, graph.relations, graph.triples).run()

val tails = model.predictTail0("http://example.org/Bob", "http://example.org/birthplace")
val heads = model.predictHead0("http://example.org/birthplace", "http://example.org/Spain")
val relations = model.predictRelation0("http://example.org/Bob", "http://example.org/Spain")

model.saveVectors("transu.bin")
val restored = TransU()
restored.loadVectors("transu.bin")
graph.model.close()
```

`predictTail0`, `predictHead0`, and `predictRelation0` return maps from candidate identifiers to scores, ordered by ascending score. When passing triples directly to `prepare`, construct each Kotlin `Triple` in subject, object, predicate order. Graph CSV and TSV files and query CSV files use subject, predicate, object order.

## Training parameters

The default settings are in [params.properties](src/main/resources/params.properties). To customize them, copy the bundled file, edit it, and retain all the common parameters listed below. Pass the file with `-p params.properties` on the CLI or to a model constructor such as `TransU("params.properties")` in Kotlin.

| Parameter | Default | Description |
| --- | --- | --- |
| `n` | 200 | Embedding dimension. |
| `rate` | 0.001 | Learning rate. |
| `margin` | 1.0 | Ranking loss margin for TransE, TransH, and TransR variants. |
| `l1Flag` | true | Distance function for TransE and TransR variants. See [Supported models](#supported-models). |
| `method` | 0 | Negative sampling for TransE, TransH, and TransR variants. Use 0 for uniform sampling or 1 for relation-specific Bernoulli sampling. |
| `nbatches` | 100 | Number of mini-batches per epoch. TransH and TransR variants give precedence to their model-specific batch sizes. |
| `nepoch` | 1000 | Number of epochs. |

### Optimizer

Set `optimizer=adam` to use Adam for CPU training with any of the eight models. The optimizer aggregates gradients by parameter within each mini-batch and advances the first and second moments and the bias-correction step for each parameter it updates. Shared vectors receive the aggregated gradient. TransR variants also use the selected optimizer for TransE pretraining.

Adam uses `β₁ = 0.9`, `β₂ = 0.999`, and `ε = 10⁻⁸`, with the learning rate set by `rate`. Retraining resets the Adam state. The `optimizer=default` setting uses SGD for TransE, TransR, and TransH variants and AdaGrad for ComplEx variants, following the original papers.

Use the following settings to match the optimizer and learning rate in the TransU paper.

```properties
optimizer = adam
rate = 0.001
```

For ComplEx variants, use `rate=0.01` to match the paper.

## Model-specific training

### TransE and TransU

Following [Algorithm 1 in Bordes et al. (2013)](https://proceedings.neurips.cc/paper_files/paper/2013/file/1cecc7a77928ca8133fa24680a88d2f9-Paper.pdf#page=3), the implementation initializes vectors of dimension $n$ uniformly over $[-6/\sqrt{n},6/\sqrt{n}]$. It normalizes relation vectors to unit L2 norm at initialization and entity vectors before each mini-batch update by normalizing them after initialization and after each update. TransE leaves predicate vector norms unconstrained during training.

Each epoch shuffles the triples and splits them into mini-batches. For each positive triple, the implementation samples a negative triple while excluding known positives. It sums the margin ranking loss gradients over the mini-batch and performs one SGD update by default. TransU normalizes the shared vectors for all training candidates, including predicates, as entity vectors and sums all gradient contributions to each vector.

TransE and TransU can train on graphs with fewer triples than mini-batches. To use the original paper's FB15K settings, specify `n=50`, `rate=0.01`, `margin=1.0`, `l1Flag=true`, `method=0`, and `nepoch=1000` in the training parameter file.

### TransH and TransUTransH

The implementation follows Wang, Zhang, Feng, and Chen's [Knowledge Graph Embedding by Translating on Hyperplanes](https://doi.org/10.1609/aaai.v28i1.8870) (AAAI 2014). It learns a unit normal vector $w_r$ and a translation vector $d_r$ for each relation. It projects the head and tail onto the relation's hyperplane and uses the paper's squared L2 score.

$$
f_r(h,t)=\|(h-(w_r^T h)w_r)+d_r-(t-(w_r^T t)w_r)\|_2^2
$$

Lower scores indicate more plausible triples. Prediction and classification thresholds use the squared L2 score. By default, training optimizes the margin ranking loss and the soft constraints from equation (4) of the paper with mini-batch SGD. Each mini-batch includes norm constraints for all entities and orthogonality constraints for all relations, and the optimizer uses the sum of the gradients. Training normalizes the relation normals to unit length after every update and excludes known positives from negative samples.

Set `n` to at least 2 for TransH variants. Saved files include the normal vectors.

| Additional parameter | Default | Description |
| --- | --- | --- |
| `transh.batchSize` | Unset | Mini-batch size. When unset, the implementation splits the epoch using `nbatches`. |
| `transh.constraintWeight` | 0.25 | Soft constraint weight $C$. |
| `transh.epsilon` | 0.01 | Orthogonality constraint tolerance $\epsilon$. |

The original paper uses these settings for FB15K link prediction over 500 epochs.

| Setting | n | rate | margin | transh.constraintWeight | transh.batchSize | method |
|---|---:|---:|---:|---:|---:|---:|
| unif | 50 | 0.005 | 0.5 | 0.015625 | 1200 | 0 |
| bern | 100 | 0.005 | 0.25 | 1.0 | 4800 | 1 |

`TransUTransH` uses the same hyperplanes and soft constraints as TransH and shares translation vectors with entity embeddings. It also saves and restores the unit normal for each relation. The current save format is `TransUTransH:3`. The loader also accepts `TransUTransH:2` and restores its saved distance function setting. When loading `TransUTransH:1`, specify the same `l1Flag` value used during training.

### TransR and TransUTransR

Following [Lin et al. (2015), Learning Entity and Relation Embeddings for Knowledge Graph Completion](https://doi.org/10.1609/aaai.v29i1.9491), the implementation computes the residual $hM_r + r - tM_r$ using the relation-specific projection matrix $M_r$.

The implementation first pretrains TransE and uses the resulting entity and relation vectors for initialization. It initializes projection matrices to the identity, using rectangular diagonal matrices when the dimensions differ. When initializing a relation vector of a different dimension, it copies the shared coordinates from the pretrained vector and truncates any excess. If the relation space has more dimensions, it samples the additional coordinates uniformly from $[-1/\sqrt{m},1/\sqrt{m}]$, where $m$ is the dimension of the relation space, to prevent zero gradients from keeping those coordinates fixed.

By default, training minimizes the margin ranking loss over positive and negative triples using SGD with summed mini-batch gradients. It constrains entity and relation vectors to an L2 norm of at most 1 and scales down an entity vector if its projection has an L2 norm greater than 1. Each batch applies the constraints to the sampled heads, tails, and negatives. At the end of training, the implementation reapplies the constraints to relation–entity pairs encountered in positive or sampled negative triples.

Training and prediction both use the L1 norm when `l1Flag=true` and the squared L2 norm from equation (8) of the paper when `false`. Adjust existing Euclidean distance thresholds to match the scoring function.

| Additional parameter | Default | Description |
| --- | --- | --- |
| `transr.relationDimension` | `n` | Relation space dimension. Set it equal to `n` for `TransUTransR`. |
| `transr.pretrainEpochs` | `nepoch` | Number of TransE pretraining epochs. A value of 0 performs initialization only. |
| `transr.batchSize` | Unset | Samples per batch. When unset, the implementation splits the epoch using `nbatches`. |

The original paper's FB15K link prediction settings are `n=50`, `transr.relationDimension=50`, `rate=0.001`, `margin=1.0`, `l1Flag=true`, `transr.batchSize=4800`, and `nepoch=500`. You can specify the number of pretraining epochs separately. For negative sampling, use `method=0` (unif) or `method=1` (bern).

`TransUTransR` shares entity and predicate vectors after TransE initialization. It learns each relation's projection matrix separately and saves it with the vectors.

### ComplEx and TransUComplEx

Based on equations (11) and (12) in the [ComplEx paper](https://proceedings.mlr.press/v48/trouillon16.pdf) and [Algorithm 1 in its supplement](https://proceedings.mlr.press/v48/trouillon16-supp.pdf), the implementation initializes vectors from the standard normal distribution and optimizes logistic loss with L2 regularization using mini-batch AdaGrad by default. It samples positives with replacement, attempts to generate `complex.negativeRatio` negatives per positive, and sums the gradients within the mini-batch. It selects the head or tail for replacement with equal probability.

`TransUComplEx` shares the complex vector (both real and imaginary parts) and optimizer state between an entity and a predicate with the same identifier. It uses the ComplEx scoring function $\operatorname{Re}(\sum_k h_k r_k \overline{t_k})$. Prediction negates the score so lower values rank higher. The parameter `n` is the complex vector dimension. The real and imaginary parts together occupy an array of length `2*n`.

| Additional parameter | Default | Description |
| --- | --- | --- |
| `complex.regWeight` | 0.001 | L2 regularization weight. |
| `complex.epsilon` | 1.0E-8 | Constant added to the accumulated squared gradients in the AdaGrad denominator. |
| `complex.negativeRatio` | 1 | Number of negative sampling attempts per positive. |
| `complex.validationInterval` | 50 | Number of epochs between validation runs. |

The [settings published by the authors](https://github.com/ttrouill/complex/blob/master/fb15k_run.py) for FB15K link prediction are `n=200`, `rate=0.5`, `complex.regWeight=0.01`, `complex.negativeRatio=10`, `nbatches=100`, `nepoch=1000`, and `complex.validationInterval=50`.

## Training with validation data

Pass a validation graph with `-v validation.ttl` during training. The subjects and objects in validation triples must appear as entities in the training graph, and the predicates must appear as predicates in the training graph. If the validation graph is empty or omitted, training runs for `nepoch` epochs.

| Models | Metric and evaluation schedule | Stopping and restoration |
| --- | --- | --- |
| TransE, TransU | Raw Mean Rank for head and tail prediction at the end of each epoch. Lower is better. | The CLI trains for `nepoch` epochs and restores the best vectors. |
| ComplEx, TransUComplEx | Filtered MRR for head and tail prediction every `complex.validationInterval` epochs and at the final epoch. Higher is better. | Training stops when the metric falls below its best value and restores the best vectors. |

In the Kotlin API, pass the training data to `prepare`, then call `run(validationTriples)` for TransE variants. A positive `patience` value stops training after that many consecutive epochs without improvement. ComplEx variants support `run(validationTriples, additionalKnownTriples)`. The rank calculation filters out those additional known triples along with the training and validation triples.

## Tests

Run the existing TransU tests to verify vector sharing, prediction candidate restrictions, and saving and loading.

```bash
./gradlew test --tests '*TransU*Test'
```

Run the full suite with `./gradlew test`.

## Server usage

See [Server.md](Server.md) for startup instructions and API details.

## Earlier implementations and performance

TransE was developed on the `master`, `coroutine`, and `fastTransE` branches.

- `master` drew on the [KB2E TransE implementation](https://github.com/thunlp/KB2E/blob/master/TransE/Train_TransE.cpp).
- `coroutine` added parallelism and faster random number generation.
- `fastTransE` adopted the [Fast-TransX](https://github.com/thunlp/Fast-TransX) algorithm.

The following historical FB15K timings include data loading and use 50 dimensions and four threads on a 3.0 GHz Intel Xeon.

| Branch | Training time |
| --- | --- |
| master | 202 seconds |
| coroutine | 148 seconds |
| fastTransE | 63 seconds |

## Citation

```bibtex
@misc{ugai2025embedding,
  author        = {Takanori Ugai},
  title         = {Embedding Method for Knowledge Graph with Densely Defined Ontology},
  year          = {2025},
  eprint        = {2504.02889},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SI},
  doi           = {10.48550/arXiv.2504.02889},
  url           = {https://arxiv.org/abs/2504.02889}
}
```
