$(function () {
      $.ajax({ type: 'GET',
	       contentType: "application/json",
	       url: 'webapi/reaction/AB-04000014',
	       }).done(function(data) {
    		   console.log(data);
$("#cluster").empty();
for (  var i = 0;  i < data.cluster.length;  i++  ) {
 
 console.log ( data.cluster[ i ] );
 
var profile = data.cluster[i].profile ;
var b = "";
if(i === data.group) {
  b = " text-white bg-primary "
}
$("#cluster").append(
'<div class="card border rounded border-primary mb-3">' +
'<div class="card-header' + b + '">' +
'<H2>Cluster' + i + '</H2>' +
'</div>' +
'<div class="card-body">' +
'<table class="table table-striped">' +
'<tbody>' +
'<tr><th>Id</th><td>' + profile["id"] + '</td></tr>' +
'<tr><th>Weight</th><td>' + profile["weight"] + '</td></tr>' +
'<tr><th>Height</th><td>' + profile["height"] + '</td></tr>' +
'<tr><th>Gender</th><td>' + profile["gender"] + '</td></tr>' +
'<tr><th>Age</th><td>' + profile["age"] + '</td></tr>' +
'</tbody>' +
'</table>' +
'<H2>Drugs</H2>' +
'<ul class="list-group" id="list' + i + '">' +
'</ul>' +
'</div>' +
'</div>'
);
for (  var j = 0;  j < data.cluster[i].drugs.length;  j++  ) {
$("#list" + i ).append("<li class='list-group-item'>" + data.cluster[i].drugs[j] + "</li>");
}
}
});
});
