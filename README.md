# TransE / TransU

RDF ナレッジグラフをベクトル空間に埋め込み、主語（head）、述語（relation）、
目的語（tail）のうち未知の要素を予測する Kotlin のプログラムです。

## 対応モデル

| モデル | 特徴 | CLI の指定 |
| --- | --- | --- |
| TransE | 平行移動によるリンク予測 | `-e TransE`（デフォルト） |
| TransU | エンティティとリレーションの埋め込みを共有する TransE | `-e TransU` |
| TransU (TransH) | 共有ベクトルと関係別超平面 | `-e TransUTransH` |
| TransR | リレーションごとの空間への射影 | `-e TransR` |
| ComplEx | 複素数ベクトルによるリンク予測 | Kotlin API から利用 |

## TransU

[Embedding Method for Knowledge Graph with Densely Defined Ontology](https://arxiv.org/abs/2504.02889)
（Takanori Ugai, 2025）で提案した TransU の TransE ベースの実装です。

主語・目的語の集合を $E$、述語の集合を $R$ とすると、学習時には
和集合 $E \cup R$ の各識別子 $x$ に対して一つのベクトル $v_x \in \mathbb{R}^n$ を割り当てます。

TransE と同じく、正例 $(h,r,t)$ に対して次の関係が成立するように学習します。

$$
v_h + v_r \approx v_t
$$

RDF では述語自体が主語や目的語になることがあります。例えば、次のように
`ex:birthplace` と `ex:placeOfBirth` の間にオントロジー上の関係を定義できます。

```turtle
@prefix ex: <http://example.org/> .

ex:Alice ex:birthplace ex:Spain .
ex:Bob ex:placeOfBirth ex:Spain .
ex:birthplace ex:translation ex:placeOfBirth .
```

TransU では各述語がエンティティとして現れた場合にも同一のベクトルを参照するため、
述語間の関係も埋め込みの学習に反映されます。

- 正例の各要素は識別子に対応する共有ベクトルを使用します。
- 負例の生成では $E \cup R$ から主語または目的語を置き換えます。
- 主語・目的語の予測候補は $E$、述語の予測候補は $R$ とし、入力グラフでの役割に従って評価します。
- 学習済みベクトルの保存・読み込みに対応しています。

## TransR 原論文の学習アルゴリズム

[Lin et al., 2015, Learning Entity and Relation Embeddings for Knowledge Graph Completion](https://doi.org/10.1609/aaai.v29i1.9491) に従い、まず TransE を事前学習し、得られたエンティティ・リレーションベクトルで初期化します。
射影行列は初期化時に単位行列（異次元の場合は矩形の対角行列）とします。関係次元が異なる場合は、事前学習したリレーションの共通成分を引き継ぎ、余分な成分を切り詰めます。関係空間の方が広い場合は追加座標を $[-1/\sqrt{d},1/\sqrt{d}]$ の一様分布で初期化し、零勾配で追加次元が固定されることを防ぎます。

正例と負例のマージンランキング損失を、ミニバッチ内の勾配を合計したSGDで最適化します。エンティティ・リレーションの L2 ノルムを1以下にし、射影後のエンティティの L2 ノルムが1を超える場合は元のベクトルを縮小します。
バッチごとにサンプリングした主語・目的語・負例へ制約を適用し、学習終了時に観測済みの全エンティティ・リレーションの組を再検証します。
学習と予測のスコアには共通して `l1Flag=true` なら L1、`false` なら論文の式(8)の二乗 L2 を使用します。従来のユークリッド距離の閾値はスコアに応じて調整してください。

| 追加パラメータ | 既定値 | 説明 |
| --- | --- | --- |
| `transr.relationDimension` | `n` | 関係空間の次元。TransU(TransR)では `n` と同じ値を指定 |
| `transr.pretrainEpochs` | `nepoch` | TransE 事前学習エポック数。0は初期化のみ |
| `transr.batchSize` | 未指定 | 1バッチのサンプル数。未指定時は `nbatches` でエポックを分割 |

原論文のFB15Kリンク予測条件は `n=50`、`transr.relationDimension=50`、`rate=0.001`、`margin=1.0`、`l1Flag=true`、`transr.batchSize=4800`、`nepoch=500` です。事前学習のエポック数は別途指定できます。負例生成は `method=0` (unif) または `method=1` (bern) です。

## TransU (TransR)

[Embedding Method for Knowledge Graph with Densely Defined Ontology](https://arxiv.org/abs/2504.02889)
に基づき、TransR の関係別射影行列を利用した TransU を実装しています。

トリプルのスコアは、関係 $r$ の射影行列 $M_r$ を用いた
$\lVert hM_r + r - tM_r\rVert$ です。
同一の識別子がエンティティと述語の両方に現れる場合、同じベクトルを共有して学習します。
負例の生成にはエンティティと述語の和集合を使用し、予測候補は入力グラフでの役割に従います。
ベクトルと射影行列は保存・読み込みできます。

```bash
./gradlew run --args="-e TransUTransR graph.ttl query.csv"
./gradlew run --args="-e TransUTransR -s transu.bin graph.ttl"
./gradlew run --args="-e TransUTransR -l transu.bin graph.ttl query.csv"
```

`-p` で既存の学習パラメータファイルを指定できます。

## ComplEx / TransU (ComplEx)

[ComplEx原論文](https://proceedings.mlr.press/v48/trouillon16.pdf) の式 (11)、(12) と
[Algorithm 1](https://proceedings.mlr.press/v48/trouillon16-supp.pdf) に基づき、
標準正規分布で初期化し、L2正則化付きロジスティック損失をミニバッチAdaGradで最適化します。
各正例から指定数の負例を生成し、同じミニバッチ内の勾配を合算して更新します。

`TransUComplEx` は、同じ識別子のエンティティと述語で複素ベクトル
（実部・虚部）および AdaGrad の勾配累積値を共有します。
スコア関数は ComplEx の $\operatorname{Re}(\sum_k h_k r_k \overline{t_k})$ です。
学習時はエンティティと述語の和集合から負例を生成し、予測候補は入力グラフでの役割に従います。
予測結果にはスコアの符号を反転した値を使用し、小さい値ほど上位となります。
パラメータ `n` は複素ベクトルの次元で、実部・虚部を合わせた配列長は `2*n` です。

```bash
./gradlew run --args="-e TransUComplEx graph.ttl query.csv"
./gradlew run --args="-e TransUComplEx -s transu-complex.bin graph.ttl"
./gradlew run --args="-e TransUComplEx -l transu-complex.bin graph.ttl query.csv"
```

通常の ComplEx は `-e ComplEx` で選択できます。
検証グラフを `-v validation.ttl` で指定すると、指定エポック間隔でFiltered MRRを計算し、
精度が低下した時点で学習を終了して最良のベクトルを復元します。
Kotlin APIでは `run(validationTriples, additionalKnownTriples)` を使用でき、
追加の既知トリプルは検証時のフィルタリングに使用します。
検証データを指定しない場合は `nepoch` 回学習します。

原論文のFB15Kリンク予測用の[著者公開設定](https://github.com/ttrouill/complex/blob/master/fb15k_run.py)は
`n=200`、`rate=0.5`、`complex.regWeight=0.01`、`complex.negativeRatio=10`、
`nbatches=100`、`nepoch=1000`、`complex.validationInterval=50` です。

## TransH

Wang, Zhang, Feng, Chen, [Knowledge Graph Embedding by Translating on Hyperplanes](https://doi.org/10.1609/aaai.v28i1.8870) (AAAI 2014) に基づく実装です。
関係ごとに単位法線ベクトル $w_r$ と平行移動ベクトル $d_r$ を学習します。
主語と目的語を関係の超平面に射影し、論文と同じ二乗L2スコアを使用します。

$$
f_r(h,t)=\|(h-(w_r^T h)w_r)+d_r-(t-(w_r^T t)w_r)\|_2^2
$$

スコアが小さいほど妥当なトリプルです。予測・分類の閾値も二乗L2スコアを指定します。
マージンランキング損失と論文の式 (4) のソフト制約をミニバッチSGDで最適化し、
各ミニバッチで全エンティティのノルム制約と全関係の直交制約を加え、勾配の総和を使用します。
更新ごとに法線を単位長に正規化します。既知の正例を負例から除外します。

```bash
./gradlew run --args="-e TransH graph.ttl query.csv"
./gradlew run --args="-e TransH -s transh.bin graph.ttl"
./gradlew run --args="-e TransH -l transh.bin graph.ttl query.csv"
```

Kotlin API は他のモデルと同様に利用できます。

```kotlin
val graph = LoadRDF("graph.ttl")
val model = TransH()
model.prepare(graph.entities, graph.relations, graph.triples).run()
val candidates = model.predictTail0("http://ex.com/A", "http://ex.com/r")
```

学習パラメータは `-p params.properties` で指定できます。

- `n`: ベクトルの次元数（2以上）
- `rate`, `margin`, `nepoch`: 学習率、マージン、エポック数
- `nbatches`: 1エポックあたりのバッチ数（全トリプルを処理）
- `transh.batchSize`: ミニバッチのサイズ（指定時は `nbatches` より優先）
- `method=0`: 一様負例生成、`method=1`: 論文のBernoulli負例生成（tph/hpt）
- `transh.constraintWeight=0.25`: ソフト制約の重み $C$
- `transh.epsilon=0.01`: 直交制約の許容値 $\epsilon$

TransHは論文に合わせて常に二乗L2距離を使用します。保存ファイルには法線も含まれます。

原論文のFB15kリンク予測設定（500エポック）は以下の通りです。

| 設定 | n | rate | margin | transh.constraintWeight | transh.batchSize | method |
|---|---:|---:|---:|---:|---:|---:|
| unif | 50 | 0.005 | 0.5 | 0.015625 | 1200 | 0 |
| bern | 100 | 0.005 | 0.25 | 1.0 | 4800 | 1 |


## TransU (TransH)

`TransUTransH` は [TransH](https://ojs.aaai.org/index.php/AAAI/article/view/8870) の関係別超平面を利用します。
関係ごとの単位法線ベクトル $w_r$ と平行移動ベクトル $r$ を学習し、
$h_\perp=h-(w_r^Th)w_r$、$t_\perp=t-(w_r^Tt)w_r$ として
$h_\perp+r-t_\perp$ の距離をスコアに用います。
新規学習では原論文と同じ二乗L2距離を使用し、小さい値ほど上位になります。
同一識別子のエンティティと述語は平行移動ベクトルを共有し、負例は両者の和集合から生成します。
予測候補は入力グラフでの役割に従います。法線と平行移動ベクトルも保存・復元されます。
TransHと共通のミニバッチSGDおよびソフト制約を使用し、共有ベクトルへの勾配を合算します。
更新後は法線を単位長に正規化します。
保存形式は `TransUTransH:3` です。従来の `TransUTransH:2` も読み込め、保存された距離関数の設定を復元します。
旧形式（`TransUTransH:1`）を読み込む場合は、学習時と同じ `l1Flag` を指定してください。

```bash
./gradlew run --args="-e TransUTransH graph.ttl query.csv"
./gradlew run --args="-e TransUTransH -s transu-transh.bin graph.ttl"
./gradlew run --args="-e TransUTransH -l transu-transh.bin graph.ttl query.csv"
```

## ビルド

JDK 21 と、同梱の Gradle Wrapper を使用します。

```bash
./gradlew shadowJar
```

リポジトリのディレクトリ名が `TransE` の場合、実行可能な JAR が
`build/libs/TransE-all.jar` に生成されます。

## コマンドラインでの利用

RDF グラフの学習とクエリによる予測を一度に実行する場合

```bash
java -jar build/libs/TransE-all.jar -e TransU graph.ttl query.csv
```

Gradle から直接実行することもできます。

```bash
./gradlew run --args="-e TransU graph.ttl query.csv"
```

### 入力ファイル

グラフファイルのデフォルト形式は Turtle です。
CSV・TSV の場合は、主語、述語、目的語の順で記述し、
`-r CSV` または `-r TSV` を指定します。

RDF vector files created before typed node identifiers were introduced must be retrained on the source RDF. Blank-node IDs are assigned in parse order, so the same RDF source must be used for saving and loading; retrain if its blank-node structure or order changes.
CSV/TSV identifiers are normalized to absolute IRIs. For vector files trained with older versions using short identifiers, retrain on the original CSV/TSV using the current loader and save with -s before loading with -l. Invalid identifiers (including unescaped whitespace) are rejected.

クエリファイルも同じ順序のヘッダーなし CSV で記述します。

上の RDF の例を `graph.ttl` に保存し、次の内容を `query.csv` に保存すると、
Bob の出生地の候補を予測できます。

```csv
http://example.org/Bob,http://example.org/birthplace,??PLACE(0.5)
```

- `??PLACE(0.5)` は埋め込みによる予測変数です。主語、述語、目的語のどの位置にも指定できます。
- `?PLACE` は SPARQL の通常の変数として使用できます。
- TransE と TransU では学習時と同じ距離（`l1Flag=true` は L1、`false` は L2）で予測し、指定した閾値より小さい候補を採用します。L1 の設定では従来のユークリッド距離を前提とした閾値を見直してください。

プログラムは予測したトリプルを元の RDF グラフに追加し、CSV から生成した SPARQL を実行して、
クエリの結果と予測スコアを出力します。

### 学習済みベクトルの保存と読み込み

```bash
java -jar build/libs/TransE-all.jar -e TransU -s transu.bin graph.ttl
java -jar build/libs/TransE-all.jar -e TransU -l transu.bin graph.ttl query.csv
```

保存時と読み込み時には同じモデルを指定してください。

### オプション

| オプション | 説明 |
| --- | --- |
| `-e` | モデル（TransE、TransH、TransR、TransU、TransUTransR、ComplEx、TransUComplEx、TransUTransH） |
| `-r` | 入力形式（TURTLE、N-TRIPLES、N3、RDF/XML、CSV、TSV） |
| `-p` | 学習パラメータファイル |
| `-v` | TransE / TransU / ComplEx / TransUComplEx の学習時の検証グラフ（学習データと同じ入力形式） |
| `-s` | 学習済みベクトルの保存先 |
| `-l` | 学習済みベクトルの読み込み元 |
| `-h` | ヘルプ |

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
```

`predictTail0`、`predictHead0`、`predictRelation0` の戻り値は、
候補の識別子と距離のマップで、距離の昇順に並びます。

## 学習パラメータ

デフォルトの設定は [params.properties](src/main/resources/params.properties) にあります。
独自の設定ファイルを用意して、CLI の `-p params.properties` または
Kotlin の `TransU("params.properties")` で指定できます。

| パラメータ | デフォルト | 説明（TransE / TransU） |
| --- | --- | --- |
| `n` | 200 | 埋め込みベクトルの次元数 |
| `rate` | 0.001 | 学習率 |
| `margin` | 1.0 | 正例と負例のマージン |
| `l1Flag` | true | 学習・予測時の距離関数（true は L1、false は L2） |
| `method` | 0 | 負例生成（0 は一様、1 はリレーションごとの統計に基づくサンプリング） |
| `nbatches` | 100 | 1エポックあたりのミニバッチ数 |
| `nepoch` | 1000 | エポック数 |

### TransE 原論文の学習アルゴリズム

[Bordes et al., 2013 の Algorithm 1](https://proceedings.neurips.cc/paper_files/paper/2013/file/1cecc7a77928ca8133fa24680a88d2f9-Paper.pdf#page=3) に従い、次元数 $n$ に対し $[-6/\sqrt{n},6/\sqrt{n}]$ の一様分布で初期化します。
リレーションは初期化時に、エンティティは各ミニバッチの更新前（実装では初期化後と各更新後）にL2ノルムを1に正規化します。TransEの述語ベクトルには学習中のノルム制約を課しません。
各エポックでトリプルを無作為に並べ替えてミニバッチに分け、正例ごとに既知正例を除く負例を生成します。マージンランキング損失の勾配をバッチ内で合計し、1回のSGD更新を行います。
TransU は述語を含む学習候補の共有ベクトルをエンティティとして正規化し、1つのベクトルへの勾配を合算します。

検証データを指定すると、各エポックのRaw Mean Rankを比較し、最良のパラメータを復元します。
CLI では `-v validation.ttl` を指定します。検証データの識別子は学習グラフに含まれている必要があります。
Kotlin API では、学習データを用いて `prepare` した後に `run(validationTriples)` を呼びます。任意の `patience` を指定すると、その回数のエポック連続で改善しない場合に終了します。
検証データを指定しない場合は `nepoch` 回学習します。

TransE / TransU ではトリプル数がバッチ数より少ないグラフでも学習を実行します。
原論文のFB15Kの設定を試す場合は、`n=50`、`rate=0.01`、`margin=1.0`、`l1Flag=true`、`method=0`、`nepoch=1000` を学習パラメータファイルで指定してください。

ComplEx の追加パラメータは次のとおりです。

```properties
complex.regWeight = 0.001
complex.epsilon = 1.0E-8
complex.negativeRatio = 1
complex.validationInterval = 50
```

## GPUによる学習と予測

GPUブランチではND4JのCUDAバックエンドを使用します。TransE、TransR、TransH、ComplExと対応するTransUモデルで、サンプリング、バッチ勾配計算、SGDまたはAdaGrad更新、予測スコアの一括計算をGPU上で実行します。TransRではTransEの事前学習もGPUで実行し、関係ごとの射影行列を更新します。TransUの共有ベクトルは勾配を集約して更新します。

`transe.batchSize`、`transr.batchSize`、`transh.batchSize`、`complex.batchSize` を0に設定するとCPU学習を使用します。TransR・TransHの正のバッチサイズ指定は `nbatches` より優先されます。TransE・ComplExは `nbatches` で学習バッチを分割し、GPUバッチサイズを上限としてさらに分割します。各モデルの `precision` は `float32` または `float64` を指定できます。同梱設定は `float32`、未指定時は `float64` です。予測順位の整列はCPUで実行します。

## テスト

TransU のベクトル共有、予測候補の制限、保存・読み込みを検証するには、
次のコマンドを実行します。

```bash
./gradlew test --tests '*TransUTest'
```

全テストは `./gradlew test` で実行できます。

サーバとしての利用方法は [Server.md](Server.md) を参照してください。

## 過去の実装と性能比較

TransE の実装は master、coroutine、fastTransE の各ブランチで開発されてきました。

- master は [KB2E の TransE 実装](https://github.com/thunlp/KB2E/blob/master/TransE/Train_TransE.cpp) を参考に実装。
- coroutine は並列化と乱数生成の高速化を実施。
- fastTransE は [Fast-TransX](https://github.com/thunlp/Fast-TransX) のアルゴリズムを採用。

過去に FB15K で計測した学習時間（データ読み込みを含む、50 次元、Intel Xeon 3.0 GHz、4 スレッド）は次のとおりです。

| ブランチ | 学習時間 |
| --- | --- |
| master | 202 秒 |
| coroutine | 148 秒 |
| fastTransE | 63 秒 |
