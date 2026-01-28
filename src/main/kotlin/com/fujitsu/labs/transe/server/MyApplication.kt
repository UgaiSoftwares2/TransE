package com.fujitsu.labs.transe.server

import org.glassfish.jersey.server.ResourceConfig
import jakarta.ws.rs.ApplicationPath

@ApplicationPath("/webapi")
class MyApplication : ResourceConfig() {
    init {
        val pred = Predictor
    }
}
