sed 's/^/T\t/' ontology.tsv > ontologyT.tsv
cat ontologyT.tsv annotation.tsv > train.tsv
java -cp build/libs/transEx-all.jar com.fujitsu.labs.transe.example.ExTransExKt -r TSV -s model.bin data/total.tsv data/train.tsv
java -cp build/libs/transEx-all.jar com.fujitsu.labs.transe.example.EvalTransExKt model.bin data/train.tsv
