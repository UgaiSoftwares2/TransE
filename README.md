# TransE / TransU

RDF ナレッジグラフをベクトル空間に埋め込み、主語（head）、述語（relation）、
目的語（tail）のうち未知の要素を予測する Kotlin のプログラムです。

## ビルド

JDK 21 と、同梱の Gradle Wrapper を使用します。コンパイルとテストは
`./gradlew test` で実行できます。

`./gradlew shadowJar` は、このリポジトリを `TransE` という名前のディレクトリに配置した場合、
`build/libs/TransE-all.jar` を生成します。現在の同梱 JAR では RDF グラフの読み込み時に
Jena の初期化が失敗するため、CLI の実行には以下の `./gradlew run` を使用してください。

## コマンドラインでの利用

以下の[入力グラフ](#入力グラフ)と[クエリ](#クエリ)を用意すると、学習と予測を一度に実行できます。

```bash
./gradlew run --args="-e TransU graph.ttl query.csv"
```

### 入力グラフ

次の Turtle グラフを `graph.ttl` に保存します。

```turtle
@prefix ex: <http://example.org/> .

ex:Alice ex:birthplace ex:Spain .
ex:Bob ex:placeOfBirth ex:Spain .
ex:birthplace ex:translation ex:placeOfBirth .
```

既定の形式は Turtle です。CSV・TSV を使う場合は `-r CSV` または
`-r TSV` を指定し、ヘッダーなしで主語、述語、目的語の順に記述します。
CSV・TSV の各要素は IRI として扱われます。相対識別子には
`http://ex.com/` が付き、未エスケープの空白などを含む識別子はエラーになります。

### クエリ

クエリはグラフの入力形式にかかわらず、主語、述語、目的語の順のヘッダーなし CSV です。
次の内容を `query.csv` に保存します。このクエリは、`birthplace` を使って Bob の出生地の候補を検索します。候補の採否は学習結果と閾値に依存します。

```csv
http://example.org/Bob,http://example.org/birthplace,??PLACE(0.5)
```

- `??PLACE(0.5)` は埋め込みによる予測変数です。予測する行には主語、述語、目的語のいずれか一つに予測変数を置き、残りの二つに定数を指定します。
- 括弧内はスコアの上限です。スコアが閾値より小さい候補を採用します。閾値を省略すると `0.0` になります。モデルごとのスコアは[対応モデル](#対応モデル)を参照してください。
- 予測変数を含まない行では、`?PLACE` のような通常の SPARQL 変数を使えます。予測行と通常の行で同じ変数名を使うと、SPARQL で結合できます。

CLI は行ごとの予測トリプルをグラフのコピーに追加し、CSV から生成した SPARQL の結果と予測スコアを出力します。
同じ予測変数が複数行に現れる場合、スコア欄には各行の候補の和集合を表示し、候補が重複すると最小スコアを採用します。
SPARQL の結合条件によって、スコア欄の候補がクエリ結果から除かれる場合があります。

### 学習済みベクトルの保存と読み込み

```bash
./gradlew run --args="-e TransU -s transu.bin graph.ttl"
./gradlew run --args="-e TransU -l transu.bin graph.ttl query.csv"
```

`-s` は学習と保存を行うため、クエリファイルは省略できます。`-l` で予測するときはグラフとクエリの両方を指定します。
保存時と読み込み時には同じモデルを選び、TransE・TransR 系で `l1Flag` を変更して学習した場合は、読み込み時にも同じ値を指定してください。

RDF の IRI はそのまま使い、リテラルと空白ノードは N-Triples 形式の識別子で保存します。
この識別方式の導入前に学習したファイルでリテラルや空白ノードの識別子が一致しない場合は、元の RDF から再学習してください。
空白ノードの識別子はパース順に依存するため、保存時と同じ RDF ソースを使い、空白ノードの構造や出現順が変わった場合は再学習してください。
短い識別子をそのまま保存した旧 CSV・TSV モデルも、現在のローダーで元データを読み、`-s` で再学習・保存してください。

### オプション

| オプション | 説明 |
| --- | --- |
| `-e` | 埋め込みモデル（[対応モデル](#対応モデル)を参照） |
| `-r` | 入力形式（TURTLE、N-TRIPLES、N3、RDF/XML、CSV、TSV） |
| `-p` | 学習パラメータファイル |
| `-v` | TransE / TransU / ComplEx / TransUComplEx の学習時の検証グラフ（学習グラフと同じ入力形式。`-l` との併用不可） |
| `-s` | 学習済みベクトルの保存先 |
| `-l` | 学習済みベクトルの読み込み元 |
| `-h` | ヘルプ |

## 対応モデル

| 基本モデルの CLI 指定 | TransU 系の CLI 指定 | スコア |
| --- | --- | --- |
| `-e TransE`（既定） | `-e TransU` | 平行移動の残差。`l1Flag=true` で L1、`false` で L2 |
| `-e TransH` | `-e TransUTransH` | 関係別超平面に射影した後の二乗 L2 |
| `-e TransR` | `-e TransUTransR` | 関係空間に射影した後の残差。`l1Flag=true` で L1、`false` で二乗 L2 |
| `-e ComplEx` | `-e TransUComplEx` | 複素数ベクトルの三重積の実部を符号反転した値 |

すべてのモデルで予測スコアが小さい候補ほど上位です。TransH 系の表記は新規学習時のスコアです。旧 TransUTransH ファイルについては [TransH と TransUTransH](#transh-と-transutransh)を参照してください。

## TransU のベクトル共有

[Embedding Method for Knowledge Graph with Densely Defined Ontology](https://arxiv.org/abs/2504.02889)
（Takanori Ugai, 2025）で提案した TransU では、基本モデルのスコア関数を使いながら、エンティティと述語の埋め込みを共有します。

主語・目的語の集合を $E$、述語の集合を $R$ とすると、学習時には
和集合 $E \cup R$ の各識別子に一つの埋め込みを割り当てます。

TransE ベースの `-e TransU` では、各識別子 $x$ に実ベクトル $v_x \in \mathbb{R}^n$ を割り当てます。正例 $(h,r,t)$ に対して次の関係が成立するように学習します。

$$
v_h + v_r \approx v_t
$$

RDF では述語自体が主語や目的語になることがあります。[入力例](#入力グラフ)では
`ex:translation` を使って `ex:birthplace` と `ex:placeOfBirth` の関係を表しています。
TransU では各述語がエンティティとして現れた場合にも同一のベクトルを参照するため、
述語間の関係も埋め込みの学習に反映されます。

- 負例の生成では $E \cup R$ から主語または目的語を置き換えます。
- 主語・目的語の予測候補は $E$、述語の予測候補は $R$ とし、入力グラフでの役割に従って評価します。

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

`predictTail0`、`predictHead0`、`predictRelation0` の戻り値は、
候補の識別子をキー、スコアを値とするマップで、スコアの昇順に並びます。
`prepare` にトリプルを直接渡す場合、Kotlin の `Triple` は主語、目的語、述語の順です。
グラフの CSV・TSV やクエリ CSV では主語、述語、目的語の順です。

## 学習パラメータ

デフォルトの設定は [params.properties](src/main/resources/params.properties) にあります。
独自の設定ファイルを用意して、CLI の `-p params.properties` または
Kotlin の `TransU("params.properties")` など、各モデルのコンストラクタで指定できます。
独自のファイルは同梱の設定をコピーして編集し、以下の共通項目はすべて残してください。

| パラメータ | デフォルト | 説明 |
| --- | --- | --- |
| `n` | 200 | 埋め込みベクトルの次元数 |
| `rate` | 0.001 | 学習率 |
| `margin` | 1.0 | ランキング損失のマージン（TransE・TransH・TransR 系） |
| `l1Flag` | true | TransE・TransR 系の距離関数。各モデルのスコアは [対応モデル](#対応モデル) を参照 |
| `method` | 0 | TransE・TransH・TransR 系の負例生成（0 は一様、1 は関係別の Bernoulli サンプリング） |
| `nbatches` | 100 | 1 エポックあたりのミニバッチ数（TransH・TransR 系ではモデル固有のバッチサイズを優先） |
| `nepoch` | 1000 | エポック数 |

### オプティマイザ

`optimizer=adam` で全 8 モデルの CPU 学習に Adamを使用できます。
ミニバッチ内の勾配をパラメータごとに集約し、更新対象のパラメータごとに一次・二次モーメントとバイアス補正用のステップを進めます。共有ベクトルには集約済みの勾配を適用します。TransR 系では TransE による事前学習にも同じオプティマイザ設定が適用されます。
`β₁ = 0.9`、`β₂ = 0.999`、`ε = 10⁻⁸` を使用し、学習率は `rate` で指定します。モデルを再学習する際には Adamの状態を初期化します。
`optimizer=default` は基本モデルの原論文に従う SGD（TransE・TransR・TransH 系）または AdaGrad（ComplEx 系）です。

TransU 提案論文の実験条件を使用する例です。

```properties
optimizer = adam
rate = 0.001
```

ComplEx 系で提案論文の条件を使用する場合は `rate=0.01` を指定します。

## モデル別の学習方法

### TransE と TransU

[Bordes et al., 2013 の Algorithm 1](https://proceedings.neurips.cc/paper_files/paper/2013/file/1cecc7a77928ca8133fa24680a88d2f9-Paper.pdf#page=3) に従い、次元数 $n$ に対し $[-6/\sqrt{n},6/\sqrt{n}]$ の一様分布で初期化します。
リレーションは初期化時に、エンティティは各ミニバッチの更新前（実装では初期化後と各更新後）にL2ノルムを1に正規化します。TransEの述語ベクトルには学習中のノルム制約を課しません。
各エポックでトリプルを無作為に並べ替えてミニバッチに分け、正例ごとに既知正例を除く負例を生成します。マージンランキング損失の勾配をバッチ内で合計し、既定では 1 回の SGD 更新を行います。
TransU は述語を含む学習候補の共有ベクトルをエンティティとして正規化し、1つのベクトルへの勾配を合算します。

TransE / TransU ではトリプル数がバッチ数より少ないグラフでも学習を実行します。
原論文のFB15Kの設定を試す場合は、`n=50`、`rate=0.01`、`margin=1.0`、`l1Flag=true`、`method=0`、`nepoch=1000` を学習パラメータファイルで指定してください。

### TransH と TransUTransH

Wang, Zhang, Feng, Chen, [Knowledge Graph Embedding by Translating on Hyperplanes](https://doi.org/10.1609/aaai.v28i1.8870) (AAAI 2014) に基づく実装です。
関係ごとに単位法線ベクトル $w_r$ と平行移動ベクトル $d_r$ を学習します。
主語と目的語を関係の超平面に射影し、論文と同じ二乗 L2スコアを使用します。

$$
f_r(h,t)=\|(h-(w_r^T h)w_r)+d_r-(t-(w_r^T t)w_r)\|_2^2
$$

スコアが小さいほど妥当なトリプルです。予測・分類の閾値も二乗 L2スコアを指定します。
マージンランキング損失と論文の式 (4) のソフト制約を既定ではミニバッチ SGD で最適化し、
各ミニバッチで全エンティティのノルム制約と全関係の直交制約を加え、勾配の総和を使用します。
更新ごとに法線を単位長に正規化します。既知の正例を負例から除外します。

TransH 系では `n` に 2 以上を指定します。

| 追加パラメータ | 既定値 | 説明 |
| --- | --- | --- |
| `transh.batchSize` | 未指定 | ミニバッチのサイズ。未指定時は `nbatches` でエポックを分割 |
| `transh.constraintWeight` | 0.25 | ソフト制約の重み $C$ |
| `transh.epsilon` | 0.01 | 直交制約の許容値 $\epsilon$ |

保存ファイルには法線も含まれます。

原論文のFB15kリンク予測設定（500エポック）は以下の通りです。

| 設定 | n | rate | margin | transh.constraintWeight | transh.batchSize | method |
|---|---:|---:|---:|---:|---:|---:|
| unif | 50 | 0.005 | 0.5 | 0.015625 | 1200 | 0 |
| bern | 100 | 0.005 | 0.25 | 1.0 | 4800 | 1 |

`TransUTransH` は TransH と同じ超平面とソフト制約を使い、平行移動ベクトルをエンティティの埋め込みと共有します。関係別の単位法線も保存・復元します。
保存形式は `TransUTransH:3` です。従来の `TransUTransH:2` も読み込め、保存された距離関数の設定を復元します。
旧形式（`TransUTransH:1`）を読み込む場合は、学習時と同じ `l1Flag` を指定してください。

### TransR と TransUTransR

[Lin et al., 2015, Learning Entity and Relation Embeddings for Knowledge Graph Completion](https://doi.org/10.1609/aaai.v29i1.9491) に従い、関係ごとの射影行列 $M_r$ を用いて、残差 $hM_r + r - tM_r$ を計算します。
まず TransE を事前学習し、得られたエンティティ・リレーションベクトルで初期化します。
射影行列は初期化時に単位行列（異次元の場合は矩形の対角行列）とします。関係次元が異なる場合は、事前学習したリレーションの共通成分を引き継ぎ、余分な成分を切り詰めます。関係空間の方が広い場合は追加座標を $[-1/\sqrt{m},1/\sqrt{m}]$（$m$ は関係空間の次元）の一様分布で初期化し、零勾配で追加次元が固定されることを防ぎます。

正例と負例のマージンランキング損失を、既定ではミニバッチ内の勾配を合計した SGD で最適化します。エンティティ・リレーションの L2 ノルムを1以下にし、射影後のエンティティの L2 ノルムが1を超える場合は元のベクトルを縮小します。
バッチごとにサンプリングした主語・目的語・負例へ制約を適用し、学習終了時に正例またはサンプリングした負例で観測した関係とエンティティの組に制約を再適用します。
学習と予測のスコアには共通して `l1Flag=true` なら L1、`false` なら論文の式(8)の二乗 L2 を使用します。従来のユークリッド距離の閾値はスコアに応じて調整してください。

| 追加パラメータ | 既定値 | 説明 |
| --- | --- | --- |
| `transr.relationDimension` | `n` | 関係空間の次元。`TransUTransR` では `n` と同じ値を指定 |
| `transr.pretrainEpochs` | `nepoch` | TransE 事前学習エポック数。0は初期化のみ |
| `transr.batchSize` | 未指定 | 1バッチのサンプル数。未指定時は `nbatches` でエポックを分割 |

原論文のFB15Kリンク予測条件は `n=50`、`transr.relationDimension=50`、`rate=0.001`、`margin=1.0`、`l1Flag=true`、`transr.batchSize=4800`、`nepoch=500` です。事前学習のエポック数は別途指定できます。負例生成は `method=0` (unif) または `method=1` (bern) です。

`TransUTransR` は TransE による初期化の後、エンティティと述語のベクトルを共有します。各関係の射影行列は個別に学習し、ベクトルとともに保存します。

### ComplEx と TransUComplEx

[ComplEx原論文](https://proceedings.mlr.press/v48/trouillon16.pdf) の式 (11)、(12) と
[Algorithm 1](https://proceedings.mlr.press/v48/trouillon16-supp.pdf) に基づき、
標準正規分布で初期化し、L2 正則化付きロジスティック損失を既定ではミニバッチ AdaGrad で最適化します。
正例を復元抽出し、正例ごとに `complex.negativeRatio` 回の負例生成を試みて、同じミニバッチ内の勾配を合算します。主語と目的語は同じ確率で置換対象に選ばれます。

`TransUComplEx` は、同じ識別子のエンティティと述語で複素ベクトル
（実部・虚部）およびオプティマイザの状態を共有します。
スコア関数は ComplEx の $\operatorname{Re}(\sum_k h_k r_k \overline{t_k})$ です。
予測結果にはスコアの符号を反転した値を使用し、小さい値ほど上位となります。
パラメータ `n` は複素ベクトルの次元で、実部・虚部を合わせた配列長は `2*n` です。

| 追加パラメータ | 既定値 | 説明 |
| --- | --- | --- |
| `complex.regWeight` | 0.001 | L2 正則化の重み |
| `complex.epsilon` | 1.0E-8 | AdaGrad の分母で累積二乗勾配に足す定数 |
| `complex.negativeRatio` | 1 | 正例 1 件あたりの負例生成の試行回数 |
| `complex.validationInterval` | 50 | 検証を実行するエポック間隔 |

原論文のFB15Kリンク予測用の[著者公開設定](https://github.com/ttrouill/complex/blob/master/fb15k_run.py)は
`n=200`、`rate=0.5`、`complex.regWeight=0.01`、`complex.negativeRatio=10`、
`nbatches=100`、`nepoch=1000`、`complex.validationInterval=50` です。

## 検証データを使った学習

検証グラフは学習時に `-v validation.ttl` で指定します。検証の主語・目的語は学習グラフのエンティティに、述語は学習グラフの述語に含まれている必要があります。検証グラフが空の場合や、検証の指定を省略した場合は `nepoch` 回学習します。

| モデル | 指標と評価時点 | 学習の終了と復元 |
| --- | --- | --- |
| TransE、TransU | 各エポック終了時に主語・目的語予測の Raw Mean Rank（小さいほど良い） | CLI は `nepoch` 回学習し、最良のベクトルを復元 |
| ComplEx、TransUComplEx | `complex.validationInterval` エポックごとと最終エポックに主語・目的語予測の Filtered MRR（大きいほど良い） | 最良値を下回った時点で終了し、最良のベクトルを復元 |

Kotlin API では、学習データを `prepare` に渡した後、TransE 系では
`run(validationTriples)` を呼びます。正の `patience` を追加すると、指定回数のエポック連続で改善しなかった時点で終了します。
ComplEx 系では `run(validationTriples, additionalKnownTriples)` を使用でき、追加の既知トリプルは学習・検証トリプルとともに順位計算のフィルタに使われます。

## テスト

TransU のベクトル共有、予測候補の制限、保存・読み込みを検証するには、
対応する既存テストを実行します。

```bash
./gradlew test --tests '*TransU*Test'
```

全テストは `./gradlew test` で実行できます。

## サーバとしての利用

起動方法と API の詳細は [Server.md](Server.md) を参照してください。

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
