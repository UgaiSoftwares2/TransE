# TransE (TransU実装ブランチ)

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
- `transh.constraintWeight=0.25`: ソフト制約の重み $C$
- `transh.epsilon=0.01`: 直交制約の許容値 $\epsilon$

TransHは論文に合わせて常に二乗L2距離を使用します。保存ファイルには法線も含まれます。

params.properties の追加パラメータ（ComplEx）

    complex.regWeight = 0.001
    complex.epsilon = 1.0E-8

- 現在 master, coroutine, fastTransE の3つのブランチがあります。
- master : ベタな実装で　ほぼ　https://github.com/thunlp/KB2E/blob/master/TransE/Train_TransE.cpp　のパクリです。初期化の部分などでthreadを使って高速化しています。
- coroutine: threadを使って、高速化を図っています。乱数発生器を高速なものに入れ替えるなどの工夫も行っています。アルゴリズム的にはmasterと同じです
- fastTransE: threadを使って、高速化を図っています。https://github.com/thunlp/Fast-TransX/blob/master/transE/transE.cpp のアルゴリズムを採用しています

手元での学習に関する性能比較では master をベースにして, fastTransEが 3倍くらい速いという結果を得ています

- FB15Kの学習時間  (n=50 CPU CORE(thread)=4 CPU=Intel Xeon 3.0GHz) : データをロードする時間を含む。うーん、CPUが欲しい
  - master : 202秒
  - coroutine : 148秒
  - fastTransE : 63秒  

https://github.com/thunlp/Fast-TransXで2桁速いと言っていますが、どこの部分を測ったのかわからないです。

CSV/TSV identifiers are normalized to absolute IRIs. For vector files trained with older versions using short identifiers, retrain on the original CSV/TSV using the current loader and save with -s before loading with -l. Invalid identifiers (including unescaped whitespace) are rejected.
