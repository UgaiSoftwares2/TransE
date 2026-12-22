# TransU 提案論文との評価結果比較

比較元は [Embedding Method for Knowledge Graph with Densely Defined Ontology, arXiv:2504.02889v1, 表1・表2](https://arxiv.org/pdf/2504.02889v1) です。

実験コードのコミットは `e1ae4d5`（`feat/transu-paper-experiments`）です。すべてのモデルが正常終了し、全評価クエリを集計しました。

## SpeckledBand

KGRC-RDF 公式データ4,342トリプルを学習・評価に使用しました。200実数成分（ComplExは実部・虚部各100）、Adam、1,000エポック、seed=0、head/tail計8,684クエリの評価です。

| モデル | 論文 MR | 論文 Hits@10 (%) | 実測 MR Raw | 実測 MR Filtered | 実測 Hits@10 Raw (%) | 実測 Hits@10 Filtered (%) |
|---|---:|---:|---:|---:|---:|---:|
| TransE | 2.10 | 89 | 15.622 | 1.779 | 84.98 | 99.79 |
| TransH | 2.02 | 84 | 16.537 | 2.694 | 82.77 | 97.43 |
| ComplEx | 1.47 | 92 | 14.856 | 1.013 | 85.54 | 100.00 |
| TransU(TransE) | 2.00 | 74 | 15.791 | 1.948 | 84.98 | 99.78 |
| TransU(TransH) | 1.98 | 82 | 15.740 | 1.897 | 85.05 | 99.83 |
| TransU(ComplEx) | 1.42 | 92 | 14.875 | 1.032 | 85.48 | 99.97 |

論文の表2ではRaw/Filteredが区別されていないため、双方の値を記載しています。

| 基本モデル | TransU化によるFiltered MRの変化 | Filtered Hits@10の変化 (pp) | 論文MRの変化 | 論文Hits@10の変化 (pp) |
|---|---:|---:|---:|---:|
| TransE | +0.169 | -0.01 | -0.10 | -15 |
| TransH | -0.797 | +2.40 | -0.04 | -2 |
| ComplEx | +0.019 | -0.03 | -0.05 | +0 |

- 今回のFiltered Mean RankではTransHへのTransU適用が改善しました。TransEとComplExへの適用は悪化しました。
- ComplEx単体が最良のMean Rank（Raw 14.856、Filtered 1.013）とHits@10（Raw 85.54%、Filtered 100%）を得ました。論文ではTransU(ComplEx)が最良のMean Rankです。
- 論文の表2では、例えばTransU(TransE)のMR 2.00とHits@10 74%を同じ整数順位から算出した場合、MRの理論的下限は3.60です。両数値の集計条件が同一であるか確認が必要です。
- 公式データの43個の述語識別子を基準にすると、主語または目的語がその集合に含まれるトリプルは68件です。論文の436件との相違があります。

実測値: [trials.csv](paper-speckled-full/trials.csv)

## FB15K

train 483,142件、valid 50,000件、test 59,071件、200次元、Adam、学習率0.001、1,000エポック、seed=0の1試行（head/tail計118,142クエリ）です。論文のTransUの平均・Bestは10試行の集計値です。

| モデル・出典 | MR Raw | MR Filtered | Hits@10 Raw (%) | Hits@10 Filtered (%) |
|---|---:|---:|---:|---:|
| TransE(Base)（論文） | 244 | 132 | 32.6 | 46.1 |
| TransE（実測） | 175.07 | 62.46 | 45.80 | 63.46 |
| TransH(Base)（論文） | 202 | 84 | 42.3 | 54.4 |
| TransH（実測） | 275.67 | 138.18 | 40.20 | 53.68 |
| TransU(TransE):Avg（論文） | 260 | 30.3 | 42.3 | 52.0 |
| TransU(TransE)（実測） | 174.76 | 63.14 | 45.34 | 62.65 |
| TransU(TransH):Avg（論文） | 220 | 48.3 | 66.6 | 70.8 |
| TransU(TransH)（実測） | 173.54 | 61.95 | 45.69 | 63.39 |

### 論文表1の既往研究とBest参考値

| モデル | MR Raw | MR Filtered | Hits@10 Raw (%) | Hits@10 Filtered (%) |
|---|---:|---:|---:|---:|
| TransE(paper) | 243 | 125 | 34.9 | 47.1 |
| TransH(paper) | 212 | 87 | 45.7 | 64.4 |
| TransU(TransE):Best | 202 | 28.2 | 40.0 | 42.4 |
| TransU(TransH):Best | 198 | 40.4 | 38.0 | 40.2 |

### TransU適用による実測値の変化

| 基本モデル | Δ MR Raw | Δ MR Filtered | Δ Hits@10 Raw (pp) | Δ Hits@10 Filtered (pp) |
|---|---:|---:|---:|---:|
| TransE | -0.31 | +0.68 | -0.46 | -0.80 |
| TransH | -102.13 | -76.23 | +5.49 | +9.71 |

Mean Rankは小さいほど、Hits@10は大きいほど良好です。1試行のため、試行間の分散・有意差は評価できません。

全モデルの集計CSV: [FB15K trials.csv](fb15k-paper-single-trial/trials.csv)。

実測CSV: [TransE](fb15k-paper-single-trial/TransE/trials.csv)、[TransH](fb15k-paper-single-trial/TransH/trials.csv)、[TransU](fb15k-paper-single-trial/TransU/trials.csv)、[TransUTransH](fb15k-paper-single-trial/TransUTransH/trials.csv)。

## 比較結果のまとめ

- SpeckledBandではTransU(TransH)のFiltered MRは2.694から1.897に29.57%改善しました。TransEとComplExではわずかに悪化し、最良モデルはComplEx単体でした。論文の最良モデルTransU(ComplEx)とは異なります。
- FB15KではTransU(TransE)のFiltered MRは62.46から63.14へ1.09%悪化、Hits@10は0.80ポイント低下しました。TransUによる改善が限定的という論文本文の説明と整合します。
- FB15KではTransU(TransH)のFiltered MRが138.18から61.95へ55.17%改善、Hits@10が9.71ポイント増加しました。論文本文の平均性能が基準モデルより低いという説明とは異なる傾向です。
- 測定時の実装（`e1ae4d5`）ではTransHは100分割のミニバッチ平均勾配とソフト制約で更新され、TransU(TransH)はサンプル単位の更新と超平面への射影を行います。この差は埋め込み共有の効果と交絡するため、今回のTransH系の改善幅を共有だけの効果として解釈することはできません。
- 表2のMRは今回のFiltered MRの範囲に近く、Hits@10はRawの範囲に比較的近いものの、論文では集計方式が明示されていません。表2の数値関係も考慮すると、当時の評価コードと集計条件を確認する必要があります。

論文では負例生成法・距離関数・Adam詳細・同点順位の処理等が明示されていないため、今回の結果は採用した実装条件での再現実験です。
