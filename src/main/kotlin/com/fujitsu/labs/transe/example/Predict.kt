package com.fujitsu.labs.transe.example

data class Person(val profile: MutableMap<String, String>, val drugs: MutableList<String>)

class Predict(id: String) {
    var profile: Map<String, String>? = mapOf("id" to id, "height" to "170cm")
    var drugs: MutableList<String>? = null
    var reaction: String? = null
    var tenki: String? = null
    var disease: String? = null
    var pReaction: String? = null
    var pTenki: String? = null
    var cluster: MutableList<Person>? = null

    init {
    }
}