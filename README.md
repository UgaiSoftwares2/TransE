# TransE (coroutineを利用した高速化版:現在のメインブランチ)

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

## 以前のcoroutine版の並列学習と予測（365464fまで）

TransE・TransD・TransH・TransRの学習で、バッチをコルーチンに分割してSGDを実行します。学習時の `threads` はプロパティで指定できます（省略時はJVMから参照可能なCPU数）。実行環境はJDK 21です。

- SGDは関係のロックを取得し、更新対象となる3エンティティのロックをID順に取得します。勾配、射影パラメータ、正規化を同じクリティカルセクション内で処理し、共有ベクトルの同時更新による消失を防ぎます。スレッド間で乱数生成器と勾配計算用作業配列を共有しません。
- 各バッチの学習を完了してから次のバッチへ進みます。各モデルの学習では倍精度配列へのインプレース更新を使用します。サンプルの処理順は実行ごとに変わり得ます。
- 既知の正例を除外する負例インデックスを構築し、負例候補が存在しない場合にも処理が終了します。バッチの端数も処理します。
- 予測は候補を分割して独立した配列範囲へスコアを書き込み、必要な場合に並列処理します。順位評価は正解候補を上回るスコアの数を求め、全候補のソートを省略します。同点の場合は候補の順序で順位を決めます。
- モデルの既存の倍精度保存形式を使用し、TransDの射影ベクトル初期化と関係予測の誤りを修正しました。

### 性能測定

FB15Kの学習483,142トリプル、50次元、5エポック、100バッチ、学習率0.001、マージン1、一様負例生成（method=0）、SGDで各1回測定しました。Intel Xeon w5-3535X、JDK 21、JVMの利用可能CPU数8、coroutine版の `threads=8` です。学習時間にはベクトル初期化と負例インデックスの構築を含みます。

| モデル | 旧coroutine (fc02ef0) 学習 | 改善後 学習 | TransU (29d4593) 学習 | 改善後/TransUの高速化倍率 |
|---|---:|---:|---:|---:|
| TransE | 1.314秒 | 1.388秒 | 2.891秒 | 2.08倍 |
| TransD | 4.790秒 | 1.757秒 | — | — |
| TransH | 5.435秒 | 2.109秒 | 5.568秒 | 2.64倍 |
| TransR | 52.533秒 | 4.702秒 | 25.356秒 | 5.39倍 |

| モデル | TransU 準備 | 改善後 準備 | TransU 全候補予測20件 | 改善後 全候補予測20件 | TransU 順位評価20件 | 改善後 順位評価20件 |
|---|---:|---:|---:|---:|---:|---:|
| TransE | 0.708秒 | 0.129秒 | 2.296秒 | 0.236秒 | 2.559秒 | 0.069秒 |
| TransD | — | 0.132秒 | — | 0.253秒 | — | 0.065秒 |
| TransH | 0.498秒 | 0.128秒 | 0.195秒 | 0.246秒 | 0.161秒 | 0.063秒 |
| TransR | 0.856秒 | 0.128秒 | 3.484秒 | 0.307秒 | 2.618秒 | 0.086秒 |

TransUブランチにはTransDが存在しません。順位評価の時間測定には学習トリプルの先頭20件を使用しました。両ブランチのモデルは学習手順に差があり、この測定は実行時間の比較です。すべての測定で、エンティティ・関係ベクトルと予測スコアの非有限値は0件でした。

### TransHの予測処理の追加測定

TransU版のTransHは提案論文に合わせた二乗L2距離でバッチ勾配を集約し、全エンティティ・全関係のソフト制約を評価します。coroutine版は従来のL1学習とロック付きサンプル単位SGD、予測時のユークリッド距離を使用します。予測候補にも差があり、coroutine版のhead/tail予測では既知の反対側エンティティを候補から除外します。

学習中の状態やJITの影響を抑えるため、同じ乱数で生成した14,951エンティティ・50次元の固定ベクトルと単位法線を使い、20件のウォームアップ後に100件ずつ予測を3回測定しました。8 CPUの環境での中央値はTransU版0.707秒（逐次処理）、coroutine版1スレッド0.616秒、coroutine版8スレッド0.546秒でした。候補数は各予測でTransU版14,951件、coroutine版14,950件です。


## TransUと同じ学習アルゴリズムによる並列処理

TransE・TransH・TransRはTransUブランチ（29d4593）の学習アルゴリズムと同じです。正例をエポックごとにシャッフルし、既知の正例を除外して負例を生成します。`threads` でワーカー数を指定します。各コルーチンは更新前のパラメータを参照し、独立した勾配配列と損失を計算します。バッチ終了時に勾配をパラメータの参照単位で合算し、共有行に一度だけSGDまたはAdamを適用します。

- TransEはL1またはL2距離（`l1Flag`）と対応する勾配、エンティティの単位長制約を使用します。初期化後に変更されたエンティティだけを再正規化します。
- TransHは二乗L2距離、超平面射影の完全な勾配、全エンティティ・関係のソフト制約を使用します。`transh.constraintWeight`、`transh.epsilon`、`transh.batchSize` に対応します。
- TransRはTransEによる事前学習と矩形単位射影行列、L1または二乗L2距離、バッチ後の射影ノルム制約を使用します。`transr.relationDimension`、`transr.pretrainEpochs`、`transr.batchSize` に対応します。
- 全候補の予測、閾値による分類、順位評価も対応する距離を使用します。予測の候補分割と順位の直接計算を維持しています。モデルの保存形式はTransUと互換で、以前のcoroutine版の保存ファイルも読み込めます。TransDは従来のロック付き並列SGDを使用します。

### アルゴリズム一致後の性能測定

前節と同じFB15K、50次元、5エポック、100バッチ、SGDで各1回測定しました。TransRにはTransEの5エポック事前学習が含まれています。8 CPUのJVM上で、`threads=1` と `threads=8` を比較しました。

| モデル | TransU版 学習（参考） | coroutine 1スレッド 学習 | coroutine 8スレッド 学習 | 8スレッド 全候補予測20件 | 8スレッド 順位評価20件 |
|---|---:|---:|---:|---:|---:|
| TransE | 2.891秒 | 3.384秒 | 3.089秒 | 0.210秒 | 0.052秒 |
| TransH | 5.568秒 | 5.859秒 | 4.749秒 | 0.229秒 | 0.047秒 |
| TransR | 25.356秒 | 27.349秒 | 23.474秒 | 0.273秒 | 0.071秒 |

固定した同一のベクトルと257組の正負例で2バッチを更新し、TransU版とcoroutine版を比較しました。SGD・AdamおよびL1/L2設定の全条件で、更新後パラメータと損失の最大絶対差は約4.73×10⁻¹¹でした。順序や乱数の違いにより、実際の学習結果は実行ごとに異なります。
