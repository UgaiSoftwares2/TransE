$(function () {
      $.ajax({ type: 'GET',
	       contentType: "application/json",
	       url: 'webapi/reaction/AB-04000014',
	       }).done(function(data) {
    		   console.log(data);
                   $("#profile").append("<tbody>");
                   $("#profile").append("<tr><th>Id</th><td>" + data["profile"]["id"] + "</td></tr>");
                   $("#profile").append("<tr><th>Weight</th><td>" + data["profile"]["weight"] + "</td></tr>");
                   $("#profile").append("<tr><th>Height</th><td>" + data["profile"]["height"] + "</td></tr>");
                   $("#profile").append("<tr><th>Gender</th><td>" + data["profile"]["gender"] + "</td></tr>");
                   $("#profile").append("<tr><th>Age</th><td>" + data["profile"]["age"] + "</td></tr>");
                   $("#profile").append("</tbody>");
                   $("#drugs").empty();
                   data.drugs.forEach((value) => {
                      console.log(value);
                      $("#drugs").append("<li class='list-group-item'>" + value + "</li>");
                   })
                   $("#reaction").empty();
                   $("#reaction").append("<tbody>");
                   $("#reaction").append("<tr><th>Reaction</th><td>" + data["reaction"] + "</td></tr>");
                   $("#reaction").append("<tr><th>Disease</th><td>" + data["disease"] + "</td></tr>");
                   $("#reaction").append("<tr><th>Tenki</th><td>" + data["tenki"] + "</td></tr>");
                   $("#reaction").append("</tbody>");
	          })
});
