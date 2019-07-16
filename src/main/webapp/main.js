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

$(function () {
    $('#b1').on('click',function() {
      var str1 = $('#from').val();
      console.log("add");
      console.log(str1);
      var json0 = str1.split("\n");
      var json00 = json0[0].split(',');
      console.log(json00);
      var json1 = [];
      json1.push(json00);
      console.log(json1);
      console.log("Stringify");
      console.log(JSON.stringify(json1));
      $('#answer').val("ANSWER ANSWER");
      $('#predict').val("PREDICT PREDICT");
      $.ajax({ type: 'POST',
	       contentType: "application/json",
	       url: 'webapi/query',
	       data: JSON.stringify(json1),
	       dataType: "json"
	       }).done(function(data) {
    		   console.log(data);
                   $('#answer').val(JSON.stringify(data.resultset, null, 2));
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
