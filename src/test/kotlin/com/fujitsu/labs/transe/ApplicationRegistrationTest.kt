package com.fujitsu.labs.transe

import com.fujitsu.labs.transe.server.CORSFilter
import com.fujitsu.labs.transe.server.MyApplication
import com.fujitsu.labs.transe.server.QueryServer
import org.glassfish.jersey.server.model.Resource
import org.junit.Assert.assertTrue
import org.junit.Test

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
}
