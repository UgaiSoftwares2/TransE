package com.fujitsu.labs.transe.server

import jakarta.ws.rs.container.ContainerRequestContext
import jakarta.ws.rs.container.ContainerResponseContext
import jakarta.ws.rs.container.ContainerResponseFilter
import jakarta.ws.rs.ext.Provider

/**
 * Implements a response filter to add Cross-Origin Resource Sharing (CORS) headers.
 * This class ensures that web applications hosted on different domains can interact with the server.
 *
 * @author garapon Author of the class.
 */
@Provider
class CORSFilter : ContainerResponseFilter {
    /**
     * Modifies the outgoing response to include CORS headers, allowing cross-origin requests.
     *
     * @param request The incoming request context.
     * @param response The outgoing response context. CORS headers are added to this object.
     */
    override fun filter(
        request: ContainerRequestContext,
        response: ContainerResponseContext,
    ) {
        // Allows requests from any origin
        response.headers.add("Access-Control-Allow-Origin", "*")
        // Specifies which headers can be used in the actual request
        response.headers.add("Access-Control-Allow-Headers", "origin, content-type, accept, authorization")
        // Indicates whether or not the response to the request can be exposed when the credentials flag is true
        response.headers.add("Access-Control-Allow-Credentials", "true")
        // Specifies the methods allowed when accessing the resource in response to a preflight request
        response.headers.add("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS, HEAD")
    }
}
