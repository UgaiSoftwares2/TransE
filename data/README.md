*  sed 's/^/O\t/' ontology.tsv > ontologyO.tsv
   * オントロジーはすべてOにする  
*  cat ontologyO.tsv annotation.tsv > train.tsv
   *  人手で作成した正解データとオントロジーを合わせて、訓練データとする
*  java -cp build/libs/transEx-all.jar com.fujitsu.labs.transe.example.ExTransExKt -r TSV -s model.bin data/total.tsv data/train.tsv
   *  訓練データを学習する
*  java -cp build/libs/transEx-all.jar com.fujitsu.labs.transe.example.EvalTransExKt model.bin data/annotation.tsv
   *  人手で作成した正解データを用いて評価する
*  java -cp build/libs/transEx-all.jar com.fujitsu.labs.transe.example.EvalTransExKt model.bin data/evalData.tsv
