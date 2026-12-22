package com.fujitsu.labs.transe.server

import jakarta.ws.rs.ApplicationPath
import org.glassfish.jersey.server.ResourceConfig
import tools.jackson.jakarta.rs.json.JacksonJsonProvider

@ApplicationPath("/webapi")
class MyApplication : ResourceConfig() {
    init {
        val pred = Predictor
        register(QueryServer::class.java)
        register(CORSFilter::class.java)
        register(JacksonJsonProvider::class.java)
    }
}
