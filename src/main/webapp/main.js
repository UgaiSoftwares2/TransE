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
      var json1 = { "source" : str1 };
      console.log(json1);
      $('#answer').html("ANSWER ANSWER");
      $('#predict').html("PREDICT PREDICT");
      /*
      $.ajax({ type: 'POST',
	       headers: { "Content-Type" : "application/json" },
	       url: 'webapi/translate?from=en&to=ja',
	       data: JSON.stringify(json1),
	       dataType: "json"
	       }).done(function(data) {
    		   console.log(data);
	           $("#translated").html(data.response.translation);
		  })
		  */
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
