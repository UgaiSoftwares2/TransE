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
