package com.fujitsu.labs.transe.server

import jakarta.ws.rs.ApplicationPath
import org.glassfish.jersey.server.ResourceConfig

@ApplicationPath("/webapi")
class MyApplication : ResourceConfig() {
    init {
        val pred = Predictor
    }
}
