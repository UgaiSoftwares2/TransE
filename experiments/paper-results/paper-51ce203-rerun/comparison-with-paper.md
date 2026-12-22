# TransU提案論文の再実験（Paper 51ce203）

2026年12月22日、Paperコミット `51ce203` で全10件の学習・評価を実施し、すべて正常終了しました。
比較対象は [TransU提案論文 arXiv:2504.02889v1 の表1・表2](https://arxiv.org/abs/2504.02889) です。

## 実験条件

- 1,000エポック、各モデル1試行、seed=0、Adam、200実数成分（ComplExは複素100次元）
- 学習率0.001（ComplEx系は0.01）、100ミニバッチ、負例1件
- SpeckledBandはKGRC-RDF公式データ4,342件を学習と評価に使用し、8,684クエリを評価
- FB15Kはtrain 483,142件、valid 50,000件、test 59,071件、118,142クエリを評価
- 評価指標はMean Rank（小さいほど良好）、Hits@10（大きいほど良好）、同点は平均順位

## SpeckledBand

| モデル | 論文 MR | 論文 Hits@10 (%) | MR Raw | MR Filtered | Hits@10 Raw (%) | Hits@10 Filtered (%) |
|---|---:|---:|---:|---:|---:|---:|
| TransE | 2.10 | 89 | 18.159 | 4.316 | 83.10 | 96.72 |
| TransH | 2.02 | 84 | 16.559 | 2.715 | 82.77 | 97.52 |
| ComplEx | 1.47 | 92 | 14.894 | 1.050 | 85.48 | 99.99 |
| TransU(TransE) | 2.00 | 74 | 18.691 | 4.848 | 82.55 | 94.10 |
| TransU(TransH) | 1.98 | 82 | 16.286 | 2.442 | 84.80 | 99.79 |
| TransU(ComplEx) | 1.42 | 92 | 14.924 | 1.081 | 85.41 | 99.99 |

論文の表2ではRaw/Filteredの区別が明示されていないため、双方を記載しました。

## FB15K

| モデル | 論文 MR Raw | 論文 MR Filtered | 論文 Hits@10 Raw (%) | 論文 Hits@10 Filtered (%) | MR Raw | MR Filtered | Hits@10 Raw (%) | Hits@10 Filtered (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TransE | 244 | 132 | 32.6 | 46.1 | 307.129 | 212.257 | 29.91 | 39.02 |
| TransH | 202 | 84 | 42.3 | 54.4 | 277.968 | 135.962 | 42.45 | 57.09 |
| TransU(TransE) | 260 | 30.3 | 42.3 | 52.0 | 381.348 | 288.199 | 25.70 | 33.79 |
| TransU(TransH) | 220 | 48.3 | 66.6 | 70.8 | 194.885 | 66.065 | 47.71 | 66.22 |

論文表1のBaseおよびTransUのAvgと比較しました。論文のTransUのAvgは10試行の平均で、今回の測定は1試行です。

## TransU適用効果

| データセット | ベースモデル | Filtered MR（ベース → TransU） | MR変化率 (%) | Filtered Hits@10変化 (pp) |
|---|---|---:|---:|---:|
| SpeckledBand | TransE | 4.316 → 4.848 | +12.33 | -2.61 |
| SpeckledBand | TransH | 2.715 → 2.442 | -10.05 | +2.27 |
| SpeckledBand | ComplEx | 1.050 → 1.081 | +2.91 | +0.00 |
| FB15K | TransE | 212.257 → 288.199 | +35.78 | -5.23 |
| FB15K | TransH | 135.962 → 66.065 | -51.41 | +9.13 |

- SpeckledBand、FB15Kの両方でTransU(TransH)がFiltered Mean RankとHits@10を改善しました。
- SpeckledBandではComplEx単体が最良のMean Rankを記録しました。論文のTransU(ComplEx)の優位性は再現されませんでした。
- FB15KでTransU(TransE)の性能は低下しました。TransU(TransH)は最良のMean RankとHits@10を記録しました。
- 各条件1試行のため、試行間の分散と統計的有意差は評価していません。

## 出力

- [試行結果CSV](trials.csv)
- [集計CSV](summary.csv)
- [データセット情報](datasets.csv)
- 各試行の設定は同梱のpropertiesファイルに記録しています。
