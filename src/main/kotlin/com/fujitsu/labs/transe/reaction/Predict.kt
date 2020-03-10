package com.fujitsu.labs.transe.reaction

data class Person(val profile: Map<String, String>, val drugs: List<String>)

class Predict(id: String) {
    var profile: Map<String, String>? = mapOf("id" to id)
    var drugs: List<String>? = null
    var reaction: String? = null
    var tenki: String? = null
    var disease: String? = null
    var pReaction: Map<String, Double>? = null
    var pTenki: Map<String, Double>? = null
    var cluster: List<Person>? = null
    var group : Int? = null

    init {
    }
}