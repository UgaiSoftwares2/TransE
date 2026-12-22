# TransE (学習ループを並列に実行するバージョン：厳密には最適化しないかもしれない)

グラフの埋め込みを利用したグラフ予測プログラム(headとrelationからtailを予測する)

利用方法

     git clone http://gitlab.forum.ac2.flab.fujitsu.co.jp/publicsoftware/transe.git
     cd transe
     java -jar build/libs/transe-all.jar graph.ttl query.csv

graph.ttlは turtle形式の RDF

query.csvは

     head,relation,tail

の列。予測する変数は ??で始め、（）でスコアをつける。例えば

    C,r2,??TAIL(-1.1)
    ?TAIL,r3,?D
    ??D(-1.1),r2,A

でC,r2につながるテールを予測し、さらにそこからr3を通して, r2,AにつながるDを予測する. 予測する変数は必ず()でスコアをつける。スコアはユークリッド距離

    java -jar transe-all.jar graph.csv query.csv
    SLF4J: Failed to load class "org.slf4j.impl.StaticLoggerBinder".
    SLF4J: Defaulting to no-operation (NOP) logger implementation
    SLF4J: See http://www.slf4j.org/codes.html#StaticLoggerBinder for further details.
    ---------------
    | TAIL | D    |
    ===============
    | ex:B | ex:D |
    ---------------
    Score of TAIL = {D=0.774406373500824, B=0.06217465549707413, C=-0.016086755320429802, A=-0.39560461044311523}
    Score of D = {A=0.6479932069778442, C=0.35318630933761597, B=-0.15827222168445587, D=-0.6884335279464722}

その他スイッチは
    java -jar build/libs/transe-all.jar -h
で確認してください

動作環境：Windows10とLinuxで確認済み (JDK8) MacOSでも動くはず

- 現在 master, coroutine, fastTransE の3つのブランチがあります。
- master : ベタな実装で　ほぼ　https://github.com/thunlp/KB2E/blob/master/TransE/Train_TransE.cpp　のパクリです。初期化の部分などでthreadを使って高速化しています。
- coroutine: threadを使って、高速化を図っています。乱数発生器を高速なものに入れ替えるなどの工夫も行っています。アルゴリズム的にはmasterと同じです
- fastTransE: threadを使って、高速化を図っています。https://github.com/thunlp/Fast-TransX/blob/master/transE/transE.cpp のアルゴリズムを採用しています

手元での学習に関する性能比較では master をベースにして, fastTransEが 3倍くらい速いという結果を得ています

- FB15Kの学習時間  (n=50 CPU CORE(thread)=16 CPU=Intel Xeon 3.0GHz) : データをロードする時間を含む。うーん、CPUが欲しい
  - master : 182秒
  - coroutine : 128秒
  - fastTransE : 40秒  

https://github.com/thunlp/Fast-TransXで2桁速いと言っていますが、どこの部分を測ったのかわからないです。


## Fast-TransX TransE

このブランチのTransEは [Fast-TransXのC++版TransE](https://github.com/thunlp/Fast-TransX/blob/master/transE/transE.cpp) に対応する並列学習モデルです。

- 内部の学習用ベクトルは連続した単精度浮動小数点配列に格納します。
- 正例インデックスを学習前に構築し、二分探索で既知の正例を除外した負例を一様に生成します。`method=1` ではBernoulli方式で主語・目的語の置換確率を調整します。
- ワーカースレッドが共有パラメータに非同期でマージンランキング損失のSGD更新を行い、ミニバッチ境界で同期します。
- スコア関数はL1距離です。各エポックのサンプリング数を学習トリプル数と一致させ、完全に密な関係にも対応します。
- Kotlin APIと既存のベクトル保存形式は倍精度配列を使用し、学習終了時に変換します。

学習時の `threads`、`nbatches`、`nepoch`、`n`、`rate`、`margin` はプロパティファイルで指定できます。


### 実測性能

FB15Kの学習483,142トリプル、100次元、8スレッド、50エポック、1バッチ、一様負例生成で3回計測した中央値です。CPUはIntel Xeon w5-3535X、JVMはJDK 21、C++はg++ 11.4（`-O3 -march=native -pthread`）です。

| 実装 | インデックス準備 | 学習 | 100件の全候補予測 |
|---|---:|---:|---:|
| 旧Kotlin版（9a8356c） | 0.805秒 | 5.862秒 | 1.888秒 |
| FastTransETrainer | 1.066秒 | 2.661秒 | 0.611秒 |
| Fast-TransX C++版 | 3.265秒（読み込み・初期化を含む） | 3.150秒 | — |

Kotlinの学習時間はベクトル初期化とDoubleArrayへの変換も含みます。C++の初期化は学習用整数IDファイルの読み込みを含みます。比較計測ではC++の `train` 関数に欠落している戻り値を追加し、50エポックで終了するようにしました。学習アルゴリズムは原コードと同じです。

### GPUブランチとの比較

上記のTransEと同じFB15K、100次元、50エポック、学習率0.001、マージン1、一様負例生成、SGDで、GPUブランチ（1321b95）をNVIDIA RTX 6000 Ada上で計測しました。GPU版はND4J CUDAバックエンドを使用し、各条件1回の計測です。

| 実装 | インデックス準備 | 学習 | 100件の全候補予測 |
|---|---:|---:|---:|
| FastTransETrainer（CPU 8スレッド） | 1.066秒 | 2.661秒 | 0.611秒 |
| GPU（バッチ上限256） | 0.540秒 | 594.743秒 | 0.917秒 |
| GPU（バッチ上限8192） | 0.556秒 | 956.357秒 | 0.771秒 |

GPUのバッチ上限256では、JavaCPPの物理メモリ上限16 GiBで13エポック目にメモリ割り当てエラーが発生しました。上限64 GiBで再計測した結果を掲載しています。この再計測の最大ホストRSSは約51.8 GiBでした。GPU版はバッチ単位で勾配を集約し、エンティティを正規化します。CPU版はサンプル単位で非同期更新するため、更新方法も異なります。ここでは実行時間を比較しており、予測精度は評価していません。

## Fast-TransX TransD・TransH・TransR

[TransD](https://github.com/thunlp/Fast-TransX/blob/master/transD/transD.cpp)、[TransH](https://github.com/thunlp/Fast-TransX/blob/master/transH/transH.cpp)、[TransR](https://github.com/thunlp/Fast-TransX/blob/master/transR/transR.cpp) のC++実装に合わせ、共通の負例インデックスとワーカープール、単精度の連続配列による学習を採用しています。

- バッチ境界で学習パラメータのスナップショットを更新し、ワーカーはスナップショットを参照して共有更新配列に非同期SGDを行います。
- 勾配計算の作業配列はワーカーごとに所有します。共有パラメータへの同時更新では更新の一部が失われる可能性があり、学習結果は実行ごとに異なります。
- TransDの動的射影、TransHの超平面射影、TransRの行列射影と制約処理を実装し、TransRの射影行列は単位行列で初期化します。
- 学習にはL1距離を使用し、既存の予測APIはユークリッド距離を使用します。既存の倍精度モデル保存形式に対応します。

### 実測性能

FB15Kの学習483,142トリプル、50次元（エンティティ・関係）、8スレッド、5エポック、100バッチ、学習率0.001、マージン1、一様負例生成で各1回計測しました。CPU、JVM、C++のコンパイル条件はTransEと同じです。

| モデル | 旧Kotlin版 学習 | 高速Kotlin版 学習 | C++版 学習 | 旧Kotlin版 20件の全候補予測 | 高速Kotlin版 20件の全候補予測 |
|---|---:|---:|---:|---:|---:|
| TransD | 4.873秒 | 1.097秒 | 1.591秒 | 0.558秒 | 0.256秒 |
| TransH | 2.048秒 | 0.823秒 | 0.939秒 | 0.594秒 | 0.253秒 |
| TransR | 11.123秒 | 4.513秒 | 7.924秒 | 0.671秒 | 0.334秒 |

Kotlinの学習時間は初期化と保存用配列への変換を含みます。C++の学習時間は初期化を除き、比較用に `train` 関数に戻り値を追加しています。C++版TransRでは初期ベクトルを与える `-init` オプションを指定し、射影行列の単位行列初期化を使用しました。共通トレーナーへの変更後、TransEも同じ100次元・50エポック条件で再計測し、学習時間2.759秒、100件の全候補予測0.614秒でした。
