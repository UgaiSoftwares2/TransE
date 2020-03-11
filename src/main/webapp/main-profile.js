var clusters = `
<H1>Cluster</H1>
<div id="cluster">
<div class="card border rounded border-primary mb-3">
  <div class="card-header">
<H2>Cluster1</H2>
  </div>
  <div class="card-body">
<table class="table table-striped">
    <tr>
      <th scope="row">Id</th>
      <td>AB-040........</td>
    </tr>
    <tr>
      <th scope="row">Weight</th>
      <td>80Kg</td>
    </tr>
    <tr>
      <th scope="row">Height</th>
      <td>160cm</td>
    </tr>
    <tr>
      <th scope="row">Disease</th>
      <td>AA</td>
    </tr>
</table>
<H2>Drugs</H2>
<ul class="list-group">
  <li class="list-group-item">Drug A</li>
  <li class="list-group-item">Drug B</li>
  <li class="list-group-item">Drug C</li>
  <li class="list-group-item">Drug D</li>
</ul>
  </div>
</div>
<div class="card border rounded border-primary mb-3">
  <div class="card-header text-white bg-primary">
<H2>Cluster2</H2>
  </div>
  <div class="card-body">
<table class="table table-striped">
    <tr>
      <th scope="row">Id</th>
      <td>AB-040........</td>
    </tr>
    <tr>
      <th scope="row">Weight</th>
      <td>80Kg</td>
    </tr>
    <tr>
      <th scope="row">Height</th>
      <td>160cm</td>
    </tr>
    <tr>
      <th scope="row">Disease</th>
      <td>AA</td>
    </tr>
</table>
<H2>Drugs</H2>
<ul class="list-group">
  <li class="list-group-item">Drug A</li>
  <li class="list-group-item">Drug B</li>
  <li class="list-group-item">Drug C</li>
  <li class="list-group-item">Drug D</li>
</ul>
  </div>
</div>
` ;

var predict = `
<H1>Reaction</H1>
<table class="table table-striped">
  <thead>
    <tr>
      <th scope="col">Reaction</th>
      <th scope="col">Score</th>
    </tr>
  </thead>
  <tbody id="preaction">
    <tr>
      <th scope="row">Reaction A</th>
      <td>0.50</td>
    </tr>
    <tr>
      <th scope="row">Reaction B</th>
      <td>0.60</td>
    </tr>
   </tbody>
</table>
<H1>Tenki</H1>
<table class="table table-striped">
  <thead>
    <tr>
      <th scope="col">Tenki</th>
      <th scope="col">Score</th>
    </tr>
  </thead>
  <tbody id="ptenki">
    <tr>
      <th scope="row">Reaction A</th>
      <td>0.50</td>
    </tr>
    <tr>
      <th scope="row">Reaction B</th>
      <td>0.60</td>
    </tr>
   </tbody>
</table>
` ;

var profile = `
<H1>Profile</H1>
<table class="table table-striped" id="profile">
</table>
<H2>Drugs</H2>
<ul class="list-group" id="drugs">
  <li class="list-group-item">Drug A</li>
  <li class="list-group-item">Drug B</li>
  <li class="list-group-item">Drug C</li>
  <li class="list-group-item">Drug D</li>
</ul>
<H2>Reaction</H2>
<table class="table table-striped" id="reaction">
    <tr>
      <th scope="row">Reaction</th>
      <td>AB-040........</td>
    </tr>
    <tr>
      <th scope="row">Tenki</th>
      <td>80Kg</td>
    </tr>
    <tr>
      <th scope="row">Disease</th>
      <td>160cm</td>
    </tr>
</table>
` ;


function getClusters(id) {
      $.ajax({ type: 'GET',
               contentType: "application/json",
               url: 'webapi/reaction/' + id,
               }).done(function(data) {
                   console.log(data);
$("#dcontent").empty();
$("#dcontent").append(clusters);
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
})
} ;
function getPredict(id) {
      $.ajax({ type: 'GET',
               contentType: "application/json",
               url: 'webapi/reaction/' + id,
               }).done(function(data) {
                   console.log(data);
                   console.log(predict);
                   $("#dcontent").empty();
                   $("#dcontent").append(predict);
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
} ;

function getProfile(id) {
      $.ajax({ type: 'GET',
	       contentType: "application/json",
	       url: 'webapi/reaction/' + id,
	       }).done(function(data) {
    		   console.log(data);
                   $("#dcontent").empty();
                   $("#dcontent").append(profile);
		   $("#profile").empty();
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
}

$(function () {
    getProfile('AB-04000014');
    $("#find").on('click', function() {
         if($("#idText").val() === '') {
         getProfile($("#idSelect option:selected").val());
         } else {
         getProfile($("#idText").val());
         }
     });
    $("#prolink").on('click', function() {
         if($("#idText").val() === '') {
         getProfile($("#idSelect option:selected").val());
         } else {
         getProfile($("#idText").val());
         }
         $("#prelink").removeClass("active");
         $("#cllink").removeClass("active");
         $("#prolink").addClass("active");
     });
    $("#prelink").on('click', function() {
         if($("#idText").val() === '') {
         getPredict($("#idSelect option:selected").val());
         } else {
         getPredict($("#idText").val());
         }
         $("#prolink").removeClass("active");
         $("#cllink").removeClass("active");
         $("#prelink").addClass("active");
     });
    $("#cllink").on('click', function() {
         if($("#idText").val() === '') {
         getClusters($("#idSelect option:selected").val());
         } else {
         getClusters($("#idText").val());
         }
         $("#prolink").removeClass("active");
         $("#prelink").removeClass("active");
         $("#cllink").addClass("active");
     });
});
