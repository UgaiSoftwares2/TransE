*  sed 's/^/O\t/' ontology.tsv > ontologyO.tsv
   * オントロジーはすべてOにする  
*  cat ontologyO.tsv annotation.tsv > train.tsv
   *  人手で作成した正解データとオントロジーを合わせて、訓練データとする
*  java -cp build/libs/transEx-all.jar com.fujitsu.labs.transe.example.ExTransExKt -r TSV -s model.bin data/total.tsv data/train.tsv
   *  訓練データをチェックする
*  java -cp build/libs/transEx-all.jar com.fujitsu.labs.transe.example.EvalTransExKt model.bin data/annotation.tsv
*  人手で作成した正解データを用いてモデルをチェックする
*  java -cp build/libs/transEx-all.jar com.fujitsu.labs.transe.example.EvalTransExKt model.bin data/evalData.tsv
*  予測リストを作成する
*  java -cp build/libs/transEx-all.jar com.fujitsu.labs.transe.example.ListTransExKt model.bin data/evalData.tsv > List.tsv
* egrep "T$" List.tsv > ListT.tsv
* egrep "F$" List.tsv > ListF.tsv

*  予測を判定評価する
*  java -cp build/libs/transEx-all.jar com.fujitsu.labs.transe.example.CountKt ListT.tsv ListF.tsv diffdata/TotalA.uniq.tsv
