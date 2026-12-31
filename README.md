# TransU 論文の再現実験

[TransU の提案論文（arXiv:2504.02889、第4節）](https://arxiv.org/abs/2504.02889) の評価手順を実行する Gradle タスク `paperExperiment` を用意しています。

| データセット | 学習・評価データ | 比較モデル | 試行回数 |
| --- | --- | --- | --- |
| FB15K | train 483,142件、valid 50,000件、test 59,071件 | TransE、TransH、TransU（TransE）、TransU（TransH） | 各10回 |
| SpeckledBand（論文中の Speckled String） | KGRC-RDF 公式データ `SpeckledBand.ttl` の4,342件を学習と評価の両方に使用 | 上記4モデル、ComplEx、TransU（ComplEx） | 各1回 |

## データセットと評価方法

**FB15K** の学習には train のみを使用します。Filtered 評価では train、valid、test の和集合を既知トリプルとして扱い、test の順位を算出します。エンティティ候補は 14,951 件、述語候補は 1,345 件です。

**SpeckledBand** の既定設定では、論文と同様に全グラフで学習・評価します。`--speckled-train-ratio 0.8` を指定すると、ソート後に固定乱数シードでシャッフルしたトリプルを学習 80%・テスト 20% に分割します。どちらの設定でも全グラフから候補を取り、エンティティ 2,234 件と述語 43 件の和集合 2,243 件を主語・目的語の候補、述語 43 件を述語予測の候補とします。

同梱 RDF で実際に述語として使われる43識別子を基準に、主語または目的語がその集合に属するトリプルを数えると68件です。論文記載の436件とは集計結果が異なるため、`datasets.csv` に実測件数を記録します。

## データの準備

### FB15K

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

### SpeckledBand

[KnowledgeGraphJapan/KGRC-RDF の公式 SpeckledBand データ](https://github.com/KnowledgeGraphJapan/KGRC-RDF/blob/d62328bd166d8b1eafde529a61ee025775ce9a64/SpeckledBand/SpeckledBand.ttl) を使用します。同梱の `SpeckledBand.ttl` はこのコミットのファイルとバイト単位で一致していることを確認済みです。
再取得する場合は次のコマンドを実行してください。

```bash
curl --fail --location --retry 2 \
  "https://raw.githubusercontent.com/KnowledgeGraphJapan/KGRC-RDF/d62328bd166d8b1eafde529a61ee025775ce9a64/SpeckledBand/SpeckledBand.ttl" \
  -o SpeckledBand.ttl
printf '%s  %s\n' c566ff5ee9764a469b1f74e77b344876eec71fa8c9d1296200e9c6c20a5f8908 SpeckledBand.ttl | sha256sum --check
```

既定の実験では同梱ファイルを読み込みます。別の場所に公式データを保存した場合は `--speckled <ファイルパス>` で指定できます。

## 既定の実験条件

論文で示された200実数成分（ComplEx は実部100・虚部100）、学習率0.001（ComplEx は0.01）、1,000エポックと Adam を既定にしています。
Adam は更新対象の埋め込み行ごとに一次・二次モーメントとステップ数を管理し、共有パラメータの勾配を合算して更新します（β₁=0.9、β₂=0.999、ε=10⁻⁸）。
`--optimizer default` を指定すると、TransE・TransH 系は SGD、ComplEx 系は AdaGrad を使用します。

論文では距離関数の選択、負例生成、バッチ分割、Adamの詳細、乱数シード、Best の選択基準、および表2の Raw/Filtered の区別が明示されていません。
現在の実験タスクでは TransE / TransU に L2 距離、TransH / TransU（TransH） に二乗 L2 距離を使用し、マージン1.0、一様負例生成、`nbatches=100`、上記の行単位の Adam、同点平均順位を採用します。全比較モデルでミニバッチ内の勾配を合算して更新し、ComplEx 系は正例あたり 1 件の負例を生成します。表2についても両方の指標を出力します。
既存モデルの初期化・損失・制約を使用するため、論文の学習実装と完全に同一の数値になることは保証されません。
表中の既往研究の数値は外部論文の参照値であり、本タスクは本リポジトリのモデルによる実測値を出力します。

## 実行

JDK 21 と同梱の Gradle Wrapper を使い、リポジトリのルートから実行します。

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

## 評価指標と出力

- Mean Rank は正解の1始まり順位の平均、Hits@10 は正解順位が10以下の割合（%）です。
- Raw は全候補、Filtered は正解以外の既知トリプルを候補から除外して評価します。スコアの同点には平均順位を適用します。
- `--output` で新規出力ディレクトリを指定できます。既定は `build/paper-experiments/<timestamp>` です。
- `datasets.csv` にデータ件数と候補数、`trials.csv` に各試行のスコア、`summary.csv` に試行平均と Filtered Mean Rank が最小の試行（Best）を記録します。
- 各試行の `.properties` に学習条件と乱数シードを保存します。試行ごとに seed を1ずつ増やし、既定の開始値は0です。
- SpeckledBand を分割した場合は、`speckled-split.properties` に分割条件と学習時に未観測だった識別子の件数を記録します。

## 実験結果

再実験は各モデル 1 試行（1,000 エポック、学習シード 0）で、主語と目的語の予測を全評価トリプルについて行いました。MR（Mean Rank）は小さいほど、Hits@10 は大きいほど良い結果です。

### FB15K（論文の表1）

コミット `51ce203` でテスト 59,071 件（118,142 クエリ）を評価しました。論文値は表1の Base と TransU の Avg です。論文の TransU の Avg は 10 試行の平均です。

| モデル | 論文 MR Raw | 論文 MR Filtered | 論文 Hits@10 Raw (%) | 論文 Hits@10 Filtered (%) | MR Raw | MR Filtered | Hits@10 Raw (%) | Hits@10 Filtered (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TransE | 244 | 132 | 32.6 | 46.1 | 307.129 | 212.257 | 29.91 | 39.02 |
| TransH | 202 | 84 | 42.3 | 54.4 | 277.968 | 135.962 | 42.45 | 57.09 |
| TransU（TransE） | 260 | 30.3 | 42.3 | 52.0 | 381.348 | 288.199 | 25.70 | 33.79 |
| TransU（TransH） | 220 | 48.3 | 66.6 | 70.8 | 194.885 | 66.065 | 47.71 | 66.22 |

TransH にベクトル共有を適用すると、Filtered MR は 135.962 から 66.065 に下がり、Filtered Hits@10 は 57.09% から 66.22% に上がりました。TransE に適用した場合は両指標が悪化しました。

### SpeckledBand（論文の表2）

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

### SpeckledBand の 80:20 ホールドアウト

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

一般的な利用方法は [TransU ブランチの README](https://github.com/UgaiSoftwares2/TransE/blob/TransU/README.md) を参照してください。
