package com.fujitsu.labs.transe.server

import jakarta.ws.rs.ApplicationPath
import org.glassfish.jersey.server.ResourceConfig

/**
 * Defines the root path for all JAX-RS resources and registers application-specific resources.
 *
 * This class extends [ResourceConfig], allowing it to specify JAX-RS components such as resources and providers.
 */
@ApplicationPath("/webapi")
class MyApplication : ResourceConfig() {
    init {
        // Registers the Predictor resource with the JAX-RS application
        register(Predictor)
    }
}
