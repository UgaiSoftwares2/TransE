package com.fujitsu.labs.transe.server

import jakarta.ws.rs.container.ContainerRequestContext
import jakarta.ws.rs.container.ContainerResponseContext
import jakarta.ws.rs.container.ContainerResponseFilter
import jakarta.ws.rs.ext.Provider

/**
 *
 * @author garapon
 */
@Provider
class CORSFilter : ContainerResponseFilter {
    override fun filter(
        request: ContainerRequestContext,
        response: ContainerResponseContext,
    ) {
        response.headers.add("Access-Control-Allow-Origin", "*")
        response.headers.add("Access-Control-Allow-Headers", "origin, content-type, accept, authorization")
        response.headers.add("Access-Control-Allow-Credentials", "true")
        response.headers.add("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS, HEAD")
    }
}
