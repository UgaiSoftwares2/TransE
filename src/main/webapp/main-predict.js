$(function () {
      $.ajax({ type: 'GET',
	       contentType: "application/json",
	       url: 'webapi/reaction/AB-04000014',
	       }).done(function(data) {
    		   console.log(data);
                   $("#preaction").empty();
                   for (const [key, value] of Object.entries(data.preaction)) {
                        console.log(key);
                   $("#preaction").append("<tr><th>"+ key + "</th><td>"+ value + "</td></tr>");
                   }
                   $("#ptenki").empty();
                   for (const [key, value] of Object.entries(data.ptenki)) {
                        console.log(key);
                   $("#ptenki").append("<tr><th>"+ key + "</th><td>"+ value + "</td></tr>");
                   }
	          })
});
