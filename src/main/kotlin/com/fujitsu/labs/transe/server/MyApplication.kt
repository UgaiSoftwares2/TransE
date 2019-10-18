package com.fujitsu.labs.transe.server

import javax.ws.rs.ApplicationPath
import org.glassfish.jersey.server.ResourceConfig

@ApplicationPath("/webapi")
class MyApplication : ResourceConfig() {
    init {
        val pred = Predictor
    }
}
