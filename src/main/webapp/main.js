function j2e () {
      var str1 = $('#fromj').val();
      console.log("add");
      console.log(str1);
      var json1 = { "source" : str1 };
      console.log(json1);
      $.ajax({ type: 'POST',
	       headers: { "Content-Type" : "application/json" },
	       url: 'webapi/translate?from=ja&to=en',
	       data: JSON.stringify(json1),
	       dataType: "json"
	       }).done(function(data) {
    		   console.log(data);
	           $("#translated2").html(data.response.translation);
		  })
}

    function render(json) {
      // SPARQL 検索の結果の JSON をデバッグ用にコンソールへ表示
      console.log(json)
      // HTML の表を生成（クラスは Bootstrap 用のデザイン指定）
      var table = $("<table>").addClass("table table-bordered table-hover")
      // SPARQL 検索の変数名を表のヘッダに表示
      var vars = json.head.vars
      var row = $("<tr>")
      $.each(vars, function() {
        row.append($("<th>").text(this))
      })
      table.append(row)
      // SPARQL 検索の結果を１件ずつ表の行に追加
      $.each(json.results.bindings, function(i, item) {
        var row = $("<tr>")
        $.each(vars, function() {
          row.append($("<td>").text(item[this].value))
        })
        table.append(row)
      })
      // 完成した表を HTML に差し込む（クラスは Bootstrap 用の幅指定）
      $("#result").addClass("span8").append(table)
    }

$(function () {
    $('#b1').on('click',function() {
      var str1 = $('#from').val();
      console.log("add");
      console.log(str1);
      var json0 = str1.split("\n");
      var json00 = json0[0].split(',');
      console.log(json00);
      var json1 = [];
      json0.forEach(function(value) {
//        json1.push(json00);
      if(! value.startsWith("#")) {
        if(value.split(',').length === 3) {
        json1.push(value.split(','));
        }
      }
      })
      console.log(json1);
      $.ajax({ type: 'POST',
	       contentType: "application/json",
	       url: 'webapi/query',
	       data: JSON.stringify(json1),
	       dataType: "json"
	       }).done(function(data) {
    		   console.log(data);
//                   $('#answer').val(JSON.stringify(data.resultset, null, 2));
                   $('#result').empty();
                   render(data.resultset);
                   $('#predict').val(JSON.stringify(data.score, null, 2));
		  })
    });
    $('#b2').on('click', function(e) { j2e()});
    $('#fromj').on('keypress', function(e) {
	console.log("Key Pressed");
        if (e.keyCode == 13) {
           if (e.shiftKey) {
             $.noop();
	   } else if ($('#fromj').val().replace(/\s/g, "").length > 0) {
	     e.preventDefault();
	     j2e();
	   }
	} else {
	   $.noop();
	}
    });
});
