package com.fujitsu.labs.transe

import com.fujitsu.labs.transe.server.CORSFilter
import com.fujitsu.labs.transe.server.MyApplication
import com.fujitsu.labs.transe.server.QueryServer
import org.glassfish.jersey.jdkhttp.JdkHttpServerFactory
import org.glassfish.jersey.server.model.Resource
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import java.time.Duration

class ApplicationRegistrationTest {
    @Test
    fun queryPostResourceIsRegistered() {
        val application = MyApplication()
        assertTrue(QueryServer::class.java in application.classes)
        assertTrue(CORSFilter::class.java in application.classes)
        val resource = Resource.from(QueryServer::class.java)
        assertTrue(
            resource.childResources.any { child ->
                child.path.trim('/') == "query" && child.resourceMethods.any { it.httpMethod == "POST" }
            },
        )
    }

    @Test
    fun queryEndpointRespondsOverHttp() {
        val server = JdkHttpServerFactory.createHttpServer(URI("http://127.0.0.1:0/"), MyApplication())
        try {
            val request =
                HttpRequest.newBuilder(URI("http://127.0.0.1:${server.address.port}/webapi/query"))
                    .timeout(Duration.ofSeconds(30))
                    .header("Content-Type", "application/json")
                    .POST(
                        HttpRequest.BodyPublishers.ofString(
                            """[["http://ex.com/0","http://purl.org/net/ns/doas#shortdesc","?description"]]""",
                        ),
                    )
                    .build()
            val response = HttpClient.newHttpClient().send(request, HttpResponse.BodyHandlers.ofString())
            assertEquals(response.body(), 200, response.statusCode())
            assertTrue(response.body().contains("general script to edit RDF/XML graph"))
            for (body in listOf("""[["A","r"]]""", """[["A","r","B","C"]]""")) {
                val invalid =
                    HttpRequest.newBuilder(request.uri())
                        .header("Content-Type", "application/json")
                        .POST(HttpRequest.BodyPublishers.ofString(body))
                        .build()
                assertEquals(400, HttpClient.newHttpClient().send(invalid, HttpResponse.BodyHandlers.ofString()).statusCode())
            }
        } finally {
            server.stop(0)
        }
    }
}
