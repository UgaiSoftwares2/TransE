# サーバとしての利用

- build/libs/transe.war を tomcatなどの server に設置する
- transe/sample.ttl としてベースとなる RDFを置く
- transe?query0=... で SPARQL を送る
- 返り値は { "resultset" : .... , "score" : ... }で resultsetの部分に SPARQL のJSONによる回答、scoreの部分に予測値のスコアを返す
 