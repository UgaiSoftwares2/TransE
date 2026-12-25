# サーバとしての利用

RDF グラフに対して、HTTP でトリプルパターンの検索と埋め込みによるリンク予測を実行できます。
サーバは TransE を使用します。モデルを選んで学習・予測するには [CLI](README.md#コマンドラインでの利用) を使用してください。

## ローカルで起動

JDK 21 を使い、リポジトリのルートで次のコマンドを実行します。
既定の設定で同梱の [sample.ttl](sample.ttl) が読み込まれます。

```bash
./gradlew appRun
```

リポジトリのディレクトリ名が `TransE` の場合、API の URL は
`http://localhost:8080/TransE/webapi/query` です。起動ログに表示された URL に
`/webapi/query` を付けてアクセスしてください。

## 設定

起動前に [server.properties](src/main/resources/server.properties) を編集すると、RDF グラフとベクトルファイルを指定できます。

| 項目 | 既定値 | 説明 |
| --- | --- | --- |
| `rdfFile` | `sample.ttl` | 検索・学習に使う RDF ファイル |
| `lang` | `TURTLE` | RDF の入力形式 |
| `vectorFile` | `vectors.bin` | 学習済み TransE ベクトルの読み込み元 |

相対パスはサーバプロセスの作業ディレクトリを基準に解決されます。外部のサーブレットコンテナに配置する場合は、設定に絶対パスを指定できます。

`vectorFile` が存在する場合、サーバはそのベクトルを読み込みます。ファイルがなければ、初期化時に
[params.properties](src/main/resources/params.properties) の設定で学習し、結果をメモリに保持します。
ベクトルを事前に保存するには、サーバと同じ RDF、入力形式、設定ファイルを指定して CLI を実行します。
既定の RDF と設定を使う例は次のとおりです。

```bash
./gradlew run --args="-e TransE -r TURTLE -p src/main/resources/params.properties -s vectors.bin sample.ttl"
```

## WAR の作成と配置

JDK 21 で WAR を作成します。入力ファイルのパスを変更する場合は、ビルド前に
`server.properties` を編集してください。

```bash
./gradlew war
```

ディレクトリ名が `TransE` の場合、生成物は `build/libs/TransE.war` です。
Tomcat 11 などの Jakarta Servlet 6.1 対応コンテナで、WAR を展開した Web アプリケーションとして配置します。
Tomcat の既定の配置先を使う例は次のとおりです。Tomcat 自体も JDK 21 で起動してください。
[Tomcat のバージョンと Servlet 仕様](https://tomcat.apache.org/whichversion)

```bash
mkdir -p "$CATALINA_BASE/webapps/TransE"
unzip build/libs/TransE.war -d "$CATALINA_BASE/webapps/TransE"
```

この配置例ではコンテキストパスが `/TransE` になります。展開後の設定は
`WEB-INF/classes/server.properties` と `WEB-INF/classes/params.properties` にあります。
[Tomcat 11 のデプロイ手順](https://tomcat.apache.org/tomcat-11.0-doc/deployer-howto.html)

## クエリ API

`POST /<コンテキストパス>/webapi/query` に `Content-Type: application/json` で送信します。
リクエストはトリプルパターンの配列です。各行は主語、述語、目的語の順に文字列を 3 つ指定します。
行の要素数が 3 以外の場合は HTTP 400 が返ります。

### 検索

`?description` は通常の SPARQL 変数です。同梱のグラフから説明文を取得できます。

```bash
curl --fail-with-body 'http://localhost:8080/TransE/webapi/query' \
  -H 'Content-Type: application/json' \
  --data '[["http://ex.com/0","http://purl.org/net/ns/doas#shortdesc","?description"]]'
```

### 予測

同じ行の目的語を `??description(0.5)` に置き換えると、既知の主語と述語から目的語を予測します。
予測変数は行ごとに 1 つ指定し、残りの 2 要素には定数を指定します。括弧内はスコアの閾値で、
スコアがこの値より小さい候補を採用します。閾値を省略すると `0.0` になります。
サーバの TransE では、`l1Flag=true` で L1、`false` で L2 の距離を使います。

### レスポンス

成功時は HTTP 200 と次のフィールドを含む JSON オブジェクトを返します。

| フィールド | 内容 |
| --- | --- |
| `resultset` | SPARQL SELECT の結果。変数名は `head.vars`、解は `results.bindings` に入ります |
| `score` | 予測変数名ごとの候補とスコアのマップ。通常の検索では空オブジェクトです |

予測トリプルはリクエスト内で使うグラフのコピーに追加されます。同じ予測変数が複数行に現れる場合、
`score` は各行の候補の和集合を持ち、候補が重複すると最小スコアを採用します。
SPARQL の結合条件によって、`score` の候補が `resultset` から除かれる場合があります。
