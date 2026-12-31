# TransE / TransU

RDF ナレッジグラフをベクトル空間に埋め込み、主語（head）、述語（relation）、
目的語（tail）のうち未知の要素 1 つを予測する Kotlin のプログラムです。

## 目次

- [対応モデル](#対応モデル)
- [利用方法](#利用方法)
- [CLI リファレンス](#cli-リファレンス)
- [学習設定](#学習設定)
- [モデル仕様](#モデル仕様)
- [評価実験](#評価実験)
- [テスト](#テスト)
- [過去の実装と性能比較](#過去の実装と性能比較)

## 対応モデル

| モデル | 特徴 | CLI の指定 |
| --- | --- | --- |
| TransE | 平行移動によるリンク予測 | `-e TransE`（既定） |
| TransU（TransE） | 同一識別子のベクトルを共有する TransE | `-e TransU` |
| TransH | 関係ごとの超平面への射影と平行移動 | `-e TransH` |
| TransU（TransH） | 同一識別子のベクトルを共有する TransH | `-e TransUTransH` |
| TransR | 関係ごとの空間への射影と平行移動 | `-e TransR` |
| TransU（TransR） | 同一識別子のベクトルを共有する TransR | `-e TransUTransR` |
| ComplEx | 複素ベクトルによるリンク予測 | `-e ComplEx` |
| TransU（ComplEx） | 同一識別子の複素ベクトルを共有する ComplEx | `-e TransUComplEx` |

## 利用方法

### ビルド

JDK 21 と同梱の Gradle Wrapper を使用します。配布用の起動スクリプトと依存ライブラリをまとめるには、次を実行します。

```bash
./gradlew installDist
```

リポジトリのディレクトリ名が `TransE` の場合、起動スクリプトは `build/install/TransE/bin/TransE` に生成されます。

`shadowJar` で生成した単体 JAR は、現行のビルド設定では RDF 読み込み時に Jena の初期化エラーが発生します。

### 入力例

コマンドを実行するディレクトリに、次の内容で `graph.ttl` と `query.csv` を作成します。

`graph.ttl` は学習用の RDF グラフです。

```turtle
@prefix ex: <http://example.org/> .

ex:Alice ex:birthplace ex:Spain .
ex:Bob ex:placeOfBirth ex:Spain .
ex:birthplace ex:translation ex:placeOfBirth .
```

`query.csv` に次の行を保存します。Bob を主語、`ex:birthplace` を述語として、目的語の候補を予測します。

```csv
http://example.org/Bob,http://example.org/birthplace,??PLACE(45.0)
```

### CLI での学習と予測

```bash
./build/install/TransE/bin/TransE -e TransU graph.ttl query.csv
```

Gradle から直接実行することもできます。

```bash
./gradlew run --args="-e TransU graph.ttl query.csv"
```

### CLI での保存と読み込み

```bash
./build/install/TransE/bin/TransE -e TransU -s transu.bin graph.ttl
./build/install/TransE/bin/TransE -e TransU -l transu.bin graph.ttl query.csv
```

`-s` では学習と保存を実行します。保存済みモデルで予測するには、同じモデルと学習時のグラフを指定して `-l` を使用します。スコアの計算に関わる設定は学習時とそろえてください。

- RDF リテラルや空白ノードを型付き識別子で扱うようになる前に保存したモデルは、元の RDF から再学習して保存してください。空白ノードの識別子は読み取り順に依存するので、構造や出現順が変わった場合も再学習してください。
- CSV・TSV の短い識別子が IRI に変換される前に保存したモデルは、現在のローダーで元のグラフを読み込んで再学習し、保存してください。

### Kotlin API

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
候補の識別子をキー、予測スコアを値とするマップです。候補はスコアの昇順に並びます。
クエリ CSV では列順が主語、述語、目的語ですが、`prepare` にトリプルを直接渡す場合の Kotlin の `Triple` は主語、目的語、述語の順です。

### サーバ

サーバの起動方法と API は [Server.md](Server.md) を参照してください。

## CLI リファレンス

### オプション

| オプション | 説明 |
| --- | --- |
| `-e` | モデル名（[対応モデル](#対応モデル)を参照） |
| `-r` | 入力形式（TURTLE、N-TRIPLES、N3、RDF/XML、CSV、TSV） |
| `-p` | 学習パラメータファイル |
| `-v` | TransE / TransU / ComplEx / TransUComplEx の学習時の検証グラフ（学習データと同じ入力形式。`-l` との併用不可） |
| `-s` | 学習済みベクトルの保存先 |
| `-l` | 学習済みベクトルの読み込み元 |
| `-h` | ヘルプ |

### グラフとクエリの形式

グラフの既定形式は Turtle です。CSV や TSV のグラフはヘッダーなしで、主語、述語、目的語の順に列を並べ、`-r CSV` または `-r TSV` を指定します。
絶対 IRI はそのまま使用し、短い識別子には `http://ex.com/` を補います。空白などを含む不正な識別子はエラーになります。

クエリはグラフの形式にかかわらず、主語、述語、目的語の順に並べたヘッダーなし CSV です。

- `??PLACE(45.0)` は予測変数です。1 行につき主語、述語、目的語のいずれか 1 か所に指定し、残りの 2 か所には既知の値を指定します。
- `?PLACE` は通常の SPARQL 変数です。予測変数を含まない行で使用し、同じ変数名で予測結果と結合できます。
- 予測スコアが閾値より小さい候補を採用します。閾値を省略すると `0.0` になります。この例では候補を確認できるよう閾値を広めに設定しています。スコアの尺度はモデルと設定に応じて変わります。

予測したトリプルを追加したグラフに対して、CSV から生成した SPARQL を実行します。クエリ結果と、変数ごとの予測候補のスコアを出力します。

## 学習設定

### パラメータファイル

TransE と TransU（TransE）の既定値は [params.properties](src/main/resources/params.properties) にあります。
独自の設定ファイルを用意して、CLI の `-p params.properties` または
Kotlin の `TransU("params.properties")` で指定できます。

| パラメータ | 既定 | 説明（TransE / TransU） |
| --- | --- | --- |
| `n` | 200 | 埋め込みベクトルの次元数 |
| `rate` | 0.001 | 学習率 |
| `margin` | 1.0 | 正例と負例のマージン |
| `l1Flag` | true | 学習・予測時の距離関数（true は L1、false は L2） |
| `method` | 0 | 負例生成（0 は一様、1 はリレーションごとの統計に基づくサンプリング） |
| `nbatches` | 100 | 1 エポックあたりのミニバッチ数の設定値（空のバッチは省略） |
| `nepoch` | 1000 | エポック数 |

### 検証データ

TransE、TransU（TransE）、ComplEx、TransU（ComplEx）は学習時の検証に対応します。CLI では `-v validation.ttl` で、学習グラフと同じ形式の検証グラフを指定します。検証トリプルの識別子は学習グラフに含まれている必要があります。検証データを省略すると `nepoch` 回学習します。

- **TransE 系**。各エポックの Raw Mean Rank を比較し、最良のパラメータを復元します。Kotlin API では `prepare` の後に `run(validationTriples)` を呼びます。`patience` を指定すると、その回数のエポック連続で改善しない場合に終了します。
- **ComplEx 系**。`complex.validationInterval` ごとと最終エポックに Filtered MRR を計算し、最良値を下回った時点で学習を終了して最良のベクトルを復元します。Kotlin API では `run(validationTriples, additionalKnownTriples)` を使用でき、追加の既知トリプルは検証時のフィルタリングに使用します。

## モデル仕様

RDF の述語は、同じグラフ内で主語や目的語としても使えます。TransU は同一識別子のベクトルを役割間で共有し、述語間の関係を埋め込みに反映します。[TransU の提案論文（Takanori Ugai, 2025）](https://arxiv.org/abs/2504.02889)

主語・目的語の識別子の集合を $E$、述語の識別子の集合を $R$ とすると、TransU は $E \cup R$ から主語または目的語を置き換えて負例を生成します。通常の予測では、主語・目的語の候補は $E$、述語の候補は $R$ です。

### TransE

#### 学習とスコア

正例 $(h,r,t)$ に対して、次の関係が成立するように学習します。予測時は $v_h + v_r - v_t$ の L1 または L2 距離を使います。

$$
v_h + v_r \approx v_t
$$

[Bordes et al., 2013 の Algorithm 1](https://proceedings.neurips.cc/paper_files/paper/2013/file/1cecc7a77928ca8133fa24680a88d2f9-Paper.pdf#page=3) に従い、次元数 $n$ に対し $[-6/\sqrt{n},6/\sqrt{n}]$ の一様分布で初期化します。
リレーションは初期化時に、エンティティは各ミニバッチの更新前（実装では初期化後と各更新後）にL2ノルムを1に正規化します。TransE の述語ベクトルには学習中のノルム制約を課しません。
各エポックでトリプルを無作為に並べ替えてミニバッチに分け、正例ごとに既知正例を除く負例を生成します。マージンランキング損失の勾配をバッチ内で合計し、既定のモデルでは1回のSGD更新を行います。論文評価タスクで Adam を指定した場合は、同じ合算勾配に対して1回のAdam更新を行います。

#### 学習設定

TransE / TransU ではトリプル数がバッチ数より少ないグラフでも学習を実行します。
原論文の FB15K の設定を試す場合は、`n=50`、`rate=0.01`、`margin=1.0`、`l1Flag=true`、`method=0`、`nepoch=1000` を学習パラメータファイルで指定してください。

#### TransU（TransE）

述語を含む $E \cup R$ の共有ベクトルをエンティティと同様に正規化し、同じベクトルへの勾配を合算します。

### TransH

#### 学習とスコア

Wang, Zhang, Feng, Chen, [Knowledge Graph Embedding by Translating on Hyperplanes](https://doi.org/10.1609/aaai.v28i1.8870) (AAAI 2014) に基づく実装です。
関係ごとに単位法線ベクトル $w_r$ と平行移動ベクトル $d_r$ を学習します。
主語と目的語を関係の超平面に射影し、論文と同じ二乗 L2 スコアを使用します。

$$
f_r(h,t)=\|(h-(w_r^T h)w_r)+d_r-(t-(w_r^T t)w_r)\|_2^2
$$

スコアが小さいほど妥当なトリプルです。予測・分類の閾値も二乗 L2 スコアを指定します。
マージンランキング損失と論文の式 (4) のソフト制約をミニバッチ SGDで最適化し、
各ミニバッチで全エンティティのノルム制約と全関係の直交制約を加え、勾配の総和を使用します。
更新ごとに法線を単位長に正規化します。既知の正例を負例から除外します。

保存ファイルには法線も含まれます。

#### 学習設定

`n` は 2 以上です。`method=0` は一様負例生成、`method=1` は関係ごとの統計（tph/hpt）に基づく Bernoulli 負例生成を指定します。

| パラメータ | 既定値 | 説明 |
| --- | --- | --- |
| `transh.batchSize` | 未指定 | ミニバッチのサイズ。指定時は `nbatches` より優先 |
| `transh.constraintWeight` | `0.25` | ソフト制約の重み $C$ |
| `transh.epsilon` | `0.01` | 直交制約の許容値 $\epsilon$ |

原論文の FB15K リンク予測設定（500エポック）は以下の通りです。

| 設定 | n | rate | margin | transh.constraintWeight | transh.batchSize | method |
|---|---:|---:|---:|---:|---:|---:|
| unif | 50 | 0.005 | 0.5 | 0.015625 | 1200 | 0 |
| bern | 100 | 0.005 | 0.25 | 1.0 | 4800 | 1 |

#### TransU（TransH）

同一識別子のエンティティと述語は平行移動ベクトルを共有します。TransH と同じ二乗 L2 スコアとソフト制約を用い、共有ベクトルへの勾配を合算します。法線と平行移動ベクトルを保存・復元できます。

保存形式は `TransUTransH:3` です。従来の `TransUTransH:2` も読み込め、保存された距離関数の設定を復元します。
旧形式（`TransUTransH:1`）を読み込む場合は、学習時と同じ `l1Flag` を指定してください。

### TransR

#### 学習とスコア

[Lin et al., 2015, Learning Entity and Relation Embeddings for Knowledge Graph Completion](https://doi.org/10.1609/aaai.v29i1.9491) に従い、まず TransE を事前学習し、得られたエンティティ・リレーションベクトルで初期化します。
射影行列は初期化時に単位行列（異次元の場合は矩形の対角行列）とします。関係次元が異なる場合は、事前学習したリレーションの共通成分を引き継ぎ、余分な成分を切り詰めます。関係空間の方が広い場合は追加座標を $[-1/\sqrt{d},1/\sqrt{d}]$ の一様分布で初期化し、零勾配で追加次元が固定されることを防ぎます。

正例と負例のマージンランキング損失を、ミニバッチ内の勾配を合計したSGDで最適化します。エンティティ・リレーションの L2 ノルムを1以下にし、射影後のエンティティの L2 ノルムが1を超える場合は元のベクトルを縮小します。
バッチごとにサンプリングした主語・目的語・負例へ制約を適用し、学習終了時に観測済みの全エンティティ・リレーションの組を再検証します。

関係 $r$ の射影行列を $M_r$ とすると、スコアは $hM_r + r - tM_r$ の距離です。学習と予測の両方で、`l1Flag=true` なら L1、`false` なら原論文の式 (8) の二乗 L2 を使用します。

#### 学習設定

| パラメータ | 既定値 | 説明 |
| --- | --- | --- |
| `transr.relationDimension` | `n` | 関係空間の次元。TransU（TransR）では `n` と同じ値を指定 |
| `transr.pretrainEpochs` | `nepoch` | TransE 事前学習エポック数。0は初期化のみ |
| `transr.batchSize` | 未指定 | 1バッチのサンプル数。未指定時は `nbatches` でエポックを分割 |

原論文の FB15K リンク予測条件は `n=50`、`transr.relationDimension=50`、`rate=0.001`、`margin=1.0`、`l1Flag=true`、`transr.batchSize=4800`、`nepoch=500` です。事前学習のエポック数は別途指定できます。負例生成は `method=0` (unif) または `method=1` (bern) です。

#### TransU（TransR）

同一の識別子がエンティティと述語の両方に現れる場合、同じベクトルを共有して学習します。
関係ごとに射影行列を持ち、TransR と同じ方法でスコアを計算します。ベクトルと射影行列を保存・復元できます。

### ComplEx

#### 学習とスコア

スコア関数は ComplEx の $\operatorname{Re}(\sum_k h_k r_k \overline{t_k})$ です。
予測結果にはスコアの符号を反転した値を使用し、小さい値ほど上位となります。

[ComplEx原論文](https://proceedings.mlr.press/v48/trouillon16.pdf) の式 (11)、(12) と
[Algorithm 1](https://proceedings.mlr.press/v48/trouillon16-supp.pdf) に基づき、
標準正規分布で初期化し、L2 正則化付きロジスティック損失をミニバッチ AdaGradで最適化します。
各正例から指定数の負例を生成し、同じミニバッチ内の勾配を合算して更新します。

#### 学習設定

`n` は複素ベクトルの次元数です。実部と虚部を合わせた配列長は `2*n` です。

| パラメータ | 既定値 | 説明 |
| --- | --- | --- |
| `complex.regWeight` | `0.001` | L2 正則化の重み |
| `complex.epsilon` | `1.0E-8` | AdaGrad の分母を安定化する定数 |
| `complex.negativeRatio` | `1` | 正例あたりの負例数 |
| `complex.validationInterval` | `50` | 検証指標を計算するエポック間隔 |

原論文の FB15K リンク予測用の[著者公開設定](https://github.com/ttrouill/complex/blob/master/fb15k_run.py)は
`n=200`、`rate=0.5`、`complex.regWeight=0.01`、`complex.negativeRatio=10`、
`nbatches=100`、`nepoch=1000`、`complex.validationInterval=50` です。

#### TransU（ComplEx）

`TransUComplEx` は、同じ識別子のエンティティと述語で複素ベクトル
（実部・虚部）および AdaGrad の勾配累積値を共有します。

## 評価実験

[TransU の提案論文（arXiv:2504.02889、第4節）](https://arxiv.org/abs/2504.02889) の評価手順を実行する Gradle タスク `paperExperiment` を用意しています。

| データセット | 学習・評価データ | 比較モデル | 試行回数 |
| --- | --- | --- | --- |
| FB15K | train 483,142件、valid 50,000件、test 59,071件 | TransE、TransH、TransU（TransE）、TransU（TransH） | 各10回 |
| SpeckledBand（論文中の Speckled String） | KGRC-RDF 公式データ `SpeckledBand.ttl` の4,342件を学習と評価の両方に使用 | 上記4モデル、ComplEx、TransU（ComplEx） | 各1回 |

### データセットと評価方法

**FB15K** の学習には train のみを使用します。Filtered 評価では train、valid、test の和集合を既知トリプルとして扱い、test の順位を算出します。エンティティ候補は 14,951 件、述語候補は 1,345 件です。

**SpeckledBand** の既定設定では、論文と同様に全グラフで学習・評価します。`--speckled-train-ratio 0.8` を指定すると、ソート後に固定乱数シードでシャッフルしたトリプルを学習 80%・テスト 20% に分割します。どちらの設定でも全グラフから候補を取り、エンティティ 2,234 件と述語 43 件の和集合 2,243 件を主語・目的語の候補、述語 43 件を述語予測の候補とします。

同梱 RDF で実際に述語として使われる43識別子を基準に、主語または目的語がその集合に属するトリプルを数えると68件です。論文記載の436件とは集計結果が異なるため、`datasets.csv` に実測件数を記録します。

### データの準備

#### FB15K

元の FB15K の `train.txt`、`valid.txt`、`test.txt`（head、relation、tail のタブ区切り）を用意します。
以下の例は [KnowledgeGraphEmbedding の公開データ](https://github.com/DeepGraphLearning/KnowledgeGraphEmbedding/tree/2e440e0f9c687314d5ff67ead68ce985dc446e3a/data/FB15k) のコミットを固定してダウンロードします。

```bash
mkdir -p data/FB15k
for split in train valid test; do
  curl --fail --location --retry 2 \
    "https://raw.githubusercontent.com/DeepGraphLearning/KnowledgeGraphEmbedding/2e440e0f9c687314d5ff67ead68ce985dc446e3a/data/FB15k/$split.txt" \
    -o "data/FB15k/$split.txt" || exit 1
done
wc -l data/FB15k/*.txt
```

元のアーカイブに含まれる `freebase_mtr100_mte100-{train,valid,test}.txt` という名前にも対応します。

#### SpeckledBand

[KnowledgeGraphJapan/KGRC-RDF の公式 SpeckledBand データ](https://github.com/KnowledgeGraphJapan/KGRC-RDF/blob/d62328bd166d8b1eafde529a61ee025775ce9a64/SpeckledBand/SpeckledBand.ttl) を使用します。同梱の `SpeckledBand.ttl` はこのコミットのファイルとバイト単位で一致していることを確認済みです。
再取得する場合は次のコマンドを実行してください。

```bash
curl --fail --location --retry 2 \
  "https://raw.githubusercontent.com/KnowledgeGraphJapan/KGRC-RDF/d62328bd166d8b1eafde529a61ee025775ce9a64/SpeckledBand/SpeckledBand.ttl" \
  -o SpeckledBand.ttl
printf '%s  %s\n' c566ff5ee9764a469b1f74e77b344876eec71fa8c9d1296200e9c6c20a5f8908 SpeckledBand.ttl | sha256sum --check
```

既定の実験では同梱ファイルを読み込みます。別の場所に公式データを保存した場合は `--speckled <ファイルパス>` で指定できます。

### 既定の実験条件

論文で示された200実数成分（ComplEx は実部100・虚部100）、学習率0.001（ComplEx は0.01）、1,000エポックと Adam を既定にしています。
Adam は更新対象の埋め込み行ごとに一次・二次モーメントとステップ数を管理し、共有パラメータの勾配を合算して更新します（β₁=0.9、β₂=0.999、ε=10⁻⁸）。
`--optimizer default` を指定すると、通常の `run` タスクと同じく、TransE・TransH 系は SGD、ComplEx 系は AdaGrad を使用します。

論文では距離関数の選択、負例生成、バッチ分割、Adamの詳細、乱数シード、Best の選択基準、および表2の Raw/Filtered の区別が明示されていません。
現在の実験タスクでは TransE / TransU に L2 距離、TransH / TransU（TransH） に二乗 L2 距離を使用し、マージン1.0、一様負例生成、`nbatches=100`、上記の行単位の Adam、同点平均順位を採用します。全比較モデルでミニバッチ内の勾配を合算して更新し、ComplEx 系は正例あたり 1 件の負例を生成します。表2についても両方の指標を出力します。
既存モデルの初期化・損失・制約を使用するため、論文の学習実装と完全に同一の数値になることは保証されません。
表中の既往研究の数値は外部論文の参照値であり、本タスクは本リポジトリのモデルによる実測値を出力します。

### 実行

```bash
# 表1（4モデル×10試行）
./gradlew paperExperiment --args="--dataset fb15k --fb15k data/FB15k"

# 表2（6 モデル、同梱データ）
./gradlew paperExperiment --args="--dataset speckled"

# SpeckledBandのシャッフル分割（学習80%、テスト20%、分割seed=0）
./gradlew paperExperiment --args="--dataset speckled --speckled-train-ratio 0.8 --speckled-split-seed 0"

# 両方の実験
./gradlew paperExperiment

# 短縮実行（全モデルを1エポック、20 実数成分で学習し、先頭100件を評価）
./gradlew paperExperiment --args="--dataset speckled --epochs 1 --dimension 20 --max-test 100"

# オプション一覧
./gradlew paperExperiment --args="--help"
```

`--models TransU,TransUTransH` でモデルを選択し、`--trials`、`--seed`、`--epochs`、`--dimension` で試行条件を変更できます。`--dimension` には 2 以上の偶数を指定します。ComplEx 系の複素次元数はその半分です。
`--task relation` は述語予測を実行します。既定の `--task entity` は各トリプルの主語と目的語の予測順位を評価します。
FB15K の全条件は計40回の学習（各1,000エポック）と全候補の順位評価を行うため、長時間かかります。

### 評価指標と出力

- Mean Rank は正解の1始まり順位の平均、Hits@10 は正解順位が10以下の割合（%）です。
- Raw は全候補、Filtered は正解以外の既知トリプルを候補から除外して評価します。スコアの同点には平均順位を適用します。
- `--output` で新規出力ディレクトリを指定できます。既定は `build/paper-experiments/<timestamp>` です。
- `datasets.csv` にデータ件数と候補数、`trials.csv` に各試行のスコア、`summary.csv` に試行平均と Filtered Mean Rank が最小の試行（Best）を記録します。
- 各試行の `.properties` に学習条件と乱数シードを保存します。試行ごとに seed を1ずつ増やし、既定の開始値は0です。
- SpeckledBand を分割した場合は、`speckled-split.properties` に分割条件と学習時に未観測だった識別子の件数を記録します。

### 実験結果

再実験は各モデル 1 試行（1,000 エポック、学習シード 0）で、主語と目的語の予測を全評価トリプルについて行いました。MR（Mean Rank）は小さいほど、Hits@10 は大きいほど良い結果です。

#### FB15K（論文の表1）

コミット `51ce203` でテスト 59,071 件（118,142 クエリ）を評価しました。論文値は表1の Base と TransU の Avg です。論文の TransU の Avg は 10 試行の平均です。

| モデル | 論文 MR Raw | 論文 MR Filtered | 論文 Hits@10 Raw (%) | 論文 Hits@10 Filtered (%) | MR Raw | MR Filtered | Hits@10 Raw (%) | Hits@10 Filtered (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TransE | 244 | 132 | 32.6 | 46.1 | 307.129 | 212.257 | 29.91 | 39.02 |
| TransH | 202 | 84 | 42.3 | 54.4 | 277.968 | 135.962 | 42.45 | 57.09 |
| TransU（TransE） | 260 | 30.3 | 42.3 | 52.0 | 381.348 | 288.199 | 25.70 | 33.79 |
| TransU（TransH） | 220 | 48.3 | 66.6 | 70.8 | 194.885 | 66.065 | 47.71 | 66.22 |

TransH にベクトル共有を適用すると、Filtered MR は 135.962 から 66.065 に下がり、Filtered Hits@10 は 57.09% から 66.22% に上がりました。TransE に適用した場合は両指標が悪化しました。

#### SpeckledBand（論文の表2）

コミット `51ce203` で全 4,342 件を学習と評価の両方に使い、8,684 クエリを評価しました。論文の表2では Raw と Filtered の区別が明示されていないため、再実験では両方を示します。

| モデル | 論文 MR | 論文 Hits@10 (%) | MR Raw | MR Filtered | Hits@10 Raw (%) | Hits@10 Filtered (%) |
|---|---:|---:|---:|---:|---:|---:|
| TransE | 2.10 | 89 | 18.159 | 4.316 | 83.10 | 96.72 |
| TransH | 2.02 | 84 | 16.559 | 2.715 | 82.77 | 97.52 |
| ComplEx | 1.47 | 92 | 14.894 | 1.050 | 85.48 | 99.99 |
| TransU（TransE） | 2.00 | 74 | 18.691 | 4.848 | 82.55 | 94.10 |
| TransU（TransH） | 1.98 | 82 | 16.286 | 2.442 | 84.80 | 99.79 |
| TransU（ComplEx） | 1.42 | 92 | 14.924 | 1.081 | 85.41 | 99.99 |

TransH にベクトル共有を適用すると、Filtered MR と Filtered Hits@10 がともに改善しました。再実験で最小の Filtered MR は ComplEx の 1.050 でした。

#### SpeckledBand の 80:20 ホールドアウト

追加実験はコミット `ffd6651` で実施しました。分割シード 0 で学習 3,473 件とテスト 869 件に分け、テストデータの 1,738 クエリを評価しました。

| モデル | MR Raw | MR Filtered | Hits@10 Raw (%) | Hits@10 Filtered (%) |
|---|---:|---:|---:|---:|
| TransE | 226.055 | 202.759 | 27.56 | 33.77 |
| TransH | 446.246 | 422.437 | 21.58 | 22.96 |
| ComplEx | 578.685 | 554.845 | 12.89 | 15.94 |
| TransU（TransE） | 219.010 | 196.682 | 24.91 | 30.67 |
| TransU（TransH） | 362.262 | 338.434 | 13.92 | 18.01 |
| TransU（ComplEx） | 564.869 | 541.036 | 8.11 | 10.64 |

ベクトル共有を適用すると、3 系統すべてで Filtered MR が下がり、Filtered Hits@10 も下がりました。各条件は 1 試行のため、試行間のばらつきや統計的有意差は評価していません。

実測 CSV と学習設定は [experiments/paper-results/](experiments/paper-results/) にあります。詳細は [FB15K と SpeckledBand の論文比較](experiments/paper-results/paper-51ce203-rerun/comparison-with-paper.md)、[ホールドアウト実験レポート](experiments/paper-results/speckled-80-20-seed0-ffd6651/report.md)、[初回の全件評価](experiments/paper-results/comparison-with-paper.md) を参照してください。

## テスト

TransU のベクトル共有、予測候補の制限、保存・読み込みを検証するには、
次のコマンドを実行します。

```bash
./gradlew test --tests '*TransUTest'
```

全テストは `./gradlew test` で実行できます。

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
