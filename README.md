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

### GPUによるTransE・TransUの学習

GPUブランチでは、TransEとその共有ベクトル版であるTransUの埋め込みをND4JのCUDAバックエンド上で初期化・学習します。
正例と有効な負例をGPU上で抽出し、関係をまたいだミニバッチで距離・損失・勾配・SGD更新・正規化を計算します。
TransUでは共有パラメータへの勾配をGPU上で集約します。

`transe.batchSize` でミニバッチの最大サンプル数を指定できます（既定値256）。
ミニバッチでは各サンプルの勾配を合計し、従来のサンプル単位の学習率 `rate` を使用します。
逐次SGDと比べて更新順序が異なるため、収束に必要なエポック数も異なる場合があります。
`transe.batchSize = 0` に設定すると従来のCPUによる逐次SGDで学習します。
`transe.precision` は `float32` または `float64` を選択できます。同梱の設定は `float32`、精度指定のない既存のパラメータファイルは `float64` です。
保存形式は従来と同じ倍精度配列です。

head・tail・relationの予測と近傍検索は、GPU上で候補をブロック単位で一括評価し、取得した距離をCPU上でソートします。

```bash
CUDA_VISIBLE_DEVICES=1 ./gradlew run --args="-e TransE -s transe.bin graph.ttl"
CUDA_VISIBLE_DEVICES=1 ./gradlew run --args="-e TransU -s transu.bin graph.ttl"
```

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

### GPUによるTransR・TransUTransRの学習

GPUブランチでは、TransRとTransUTransRの埋め込みと関係別射影行列の初期化から学習までND4JのCUDAバックエンド上で処理します。
埋め込みは従来と同じ範囲の打ち切り正規分布からGPU上で生成し、射影行列は単位行列として初期化します。
同じ関係のサンプルをまとめ、距離・勾配・正規化をミニバッチで計算します。
パラメータファイルの `transr.batchSize` でバッチの最大サンプル数を指定できます（既定値128）。
`0` に設定すると従来のCPUによる逐次SGDで学習します。
`transr.precision` ではGPU学習の精度を `float32`（単精度）または `float64`（倍精度）から選択できます。
同梱の `params.properties` は `float32` を使用し、精度指定のない既存のパラメータファイルは `float64` で学習します。
単精度はGPUメモリを節約できますが、倍精度と丸め誤差が異なります。学習後の保存形式は従来の倍精度配列です。
ミニバッチでは勾配の平均を使うため、学習率 `rate` や収束に必要なエポック数が逐次SGDと異なる場合があります。
射影後のノルム制約は、更新したエンティティベクトルをスケーリングして満たします。
正例と負例を一つの行列として処理し、射影・勾配計算でGPUの行列積を共用します。
正例の抽出、関係ごとの分類、負例の生成はGPU上でまとめて行います。
CPUでは関係別のサンプル数を用いてミニバッチの実行順序を決定します。
既知の正例から作成した索引をGPUに保持し、置換可能なエンティティから一様に抽出します。
片側の置換先がすべて正例なら反対側を使用し、両側とも置換できないサンプルは除外します。
正例・負例IDは複数のミニバッチ分をGPU上で共有パラメータの行に集約し、そのまま勾配計算に利用されます。
SGDの更新はAXPY演算で行い、埋め込みと射影後のノルム制約をまとめて適用します。
head・tail・relationの予測と近傍検索でも、GPU上の埋め込み行列を再利用し、候補をブロック単位で一括評価します。

```bash
CUDA_VISIBLE_DEVICES=1 ./gradlew run --args="-e TransR -s transr.bin graph.ttl"
CUDA_VISIBLE_DEVICES=1 ./gradlew run --args="-e TransUTransR -s transu.bin graph.ttl"
```

## TransU (ComplEx)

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
両モデルで初期化、正例・負例サンプリング、複素スコアと勾配の計算、AdaGrad、および予測スコア計算にND4Jを使用します。
GPU学習はミニバッチ内の正例・有効な負例の勾配を共有パラメータごとに合計し、その二乗をAdaGradの累積値に加えます。
従来のサンプル単位学習と更新頻度が異なります。予測順位の整列はCPUで行います。

## TransH

Wang, Zhang, Feng, Chen, [Knowledge Graph Embedding by Translating on Hyperplanes](https://doi.org/10.1609/aaai.v28i1.8870) (AAAI 2014) に基づく実装です。
関係ごとに単位法線ベクトル $w_r$ と平行移動ベクトル $d_r$ を学習します。
主語と目的語を関係の超平面に射影し、論文と同じ二乗L2スコアを使用します。

$$
f_r(h,t)=\|(h-(w_r^T h)w_r)+d_r-(t-(w_r^T t)w_r)\|_2^2
$$

スコアが小さいほど妥当なトリプルです。予測・分類の閾値も二乗L2スコアを指定します。
マージンランキング損失と論文の式 (4) のソフト制約をミニバッチSGDで最適化し、
各バッチで出現したパラメータの制約を一度ずつ加え、バッチ平均勾配を使用します。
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
- `method=0`: 一様負例生成、`method=1`: 論文のBernoulli負例生成（tph/hpt）
- `transh.batchSize=1024`: GPUミニバッチの最大サイズ（`0` は従来のCPU学習・予測を使用）。TransHは `nbatches` による分割を維持し、それをGPUバッチ上限でさらに分割します。
- `transh.precision=float32`: GPU学習時の精度（`float32` または `float64`。省略時は `float64`）
- `transh.constraintWeight=0.25`: ソフト制約の重み $C$
- `transh.epsilon=0.01`: 直交制約の許容値 $\epsilon$

TransHは論文に合わせて常に二乗L2距離を使用します。保存ファイルには法線も含まれます。


## TransU (TransH)

`TransUTransH` は [TransH](https://ojs.aaai.org/index.php/AAAI/article/view/8870) の関係別超平面を利用します。
関係ごとの単位法線ベクトル $w_r$ と平行移動ベクトル $r$ を学習し、
$h_\perp=h-(w_r^Th)w_r$、$t_\perp=t-(w_r^Tt)w_r$ として
$h_\perp+r-t_\perp$ の距離をスコアに用います。
`l1Flag=true` では L1 距離、`false` では二乗 L2 距離を使用し、小さい値ほど上位になります。
同一識別子のエンティティと述語は平行移動ベクトルを共有し、負例は両者の和集合から生成します。
予測候補は入力グラフでの役割に従います。法線と平行移動ベクトルも保存・復元されます。
学習にはマージンランキング損失と SGD を使用し、更新後に法線を単位長に、
平行移動ベクトルを対応する超平面上に射影します。
`n` は2以上で、1エポックにつきトリプル数と同じ回数の負例サンプリングを行います。
保存ファイルには距離関数の設定も含まれ、ロード時に自動で復元されます。
旧形式（`TransUTransH:1`）を読み込む場合は、学習時と同じ `l1Flag` を指定してください。
TransHと同じGPU設定を使用します。GPUではミニバッチ内の勾配を集約して更新し、共有ベクトルに対応する超平面制約も適用します。
両モデルともGPU設定時は初期化・負例生成・超平面射影・勾配計算・SGD・予測スコア計算をND4Jで実行し、予測順位の整列はCPUで実行します。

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
- TransE と TransU では予測スコアにユークリッド距離を用い、指定した閾値より小さい候補を採用します。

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
| `l1Flag` | true | 学習時の距離関数（true は L1、false は二乗 L2） |
| `method` | 0 | 負例生成（0 は一様、1 はリレーションごとの統計に基づくサンプリング） |
| `nbatches` | 100 | バッチ数 |
| `nepoch` | 1000 | エポック数 |

TransU ではトリプル数がバッチ数より少ないグラフでも学習を実行します。

ComplEx の追加パラメータは次のとおりです。

```properties
complex.batchSize = 1024
complex.precision = float32
complex.regWeight = 0.001
complex.epsilon = 1.0E-8
```

`complex.batchSize=0` で従来のCPU学習・予測を使用できます。
`complex.precision` はGPU学習時の精度（`float32` または `float64`、省略時は `float64`）です。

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
