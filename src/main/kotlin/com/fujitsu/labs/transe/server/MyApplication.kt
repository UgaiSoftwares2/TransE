package com.fujitsu.labs.transe.server

import jakarta.ws.rs.ApplicationPath
import org.glassfish.jersey.server.ResourceConfig
import tools.jackson.jakarta.rs.json.JacksonJsonProvider

/**
 * Defines the root path for all JAX-RS resources and registers application-specific resources.
 *
 * This class extends [ResourceConfig], allowing it to specify JAX-RS components such as resources and providers.
 */
@ApplicationPath("/webapi")
class MyApplication : ResourceConfig() {
    init {
        register(QueryServer::class.java)
        register(CORSFilter::class.java)
        register(JacksonJsonProvider::class.java)
    }
}
