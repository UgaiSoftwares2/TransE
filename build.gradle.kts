import org.gradle.api.tasks.testing.logging.TestExceptionFormat
import org.gradle.jvm.tasks.Jar
import io.gitlab.arturbosch.detekt.extensions.DetektExtension

repositories {
    mavenCentral()
    maven(url = "http://repo.spring.io/plugins-release/")
    maven(url = "http://repo.spring.io/libs-milestone/")
    maven(url = "https://plugins.gradle.org/m2/")
}

val ktlintCfg by configurations.creating

dependencies {
    implementation(kotlin("stdlib-jdk8"))
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.3.3")
//  compile("org.nd4j:nd4j-cuda-10.1-platform:1.0.0-beta4")
//  compile("org.nd4j:nd4j-api:1.0.0-beta4")
//    implementation("org.nd4j:nd4j-native-platform:0.9.1")
    implementation("com.github.haifengl:smile-core:2.5.0")
    implementation("com.github.haifengl:smile-math:2.5.0")
    implementation("com.opencsv:opencsv:5.1")
    implementation("org.apache.jena:jena-core:3.16.0")
    implementation("org.apache.jena:jena-arq:3.16.0")
    implementation("io.github.microutils:kotlin-logging:1.8.3")
    implementation("org.slf4j:slf4j-api:1.7.30")
    implementation("org.slf4j:slf4j-log4j12:1.7.30")
    implementation("org.glassfish.jersey.containers:jersey-container-servlet:2.29.1")
    implementation("org.glassfish.jersey.media:jersey-media-json-jackson:2.29.1")
    implementation("org.glassfish.jersey.inject:jersey-hk2:2.29.1")
    implementation("org.glassfish.jersey.media:jersey-media-multipart:2.29.1")
    implementation("com.fasterxml.jackson.jaxrs:jackson-jaxrs-json-provider:2.10.0")
    implementation("io.swagger.core.v3:swagger-jaxrs2:2.1.1")
    implementation("io.swagger.core.v3:swagger-jaxrs2-servlet-initializer:2.1.1")
    testImplementation("junit:junit:4.13")
    testImplementation("org.assertj:assertj-core:3.13.2")
    testImplementation("com.nhaarman.mockitokotlin2:mockito-kotlin:2.2.0")
    providedCompile("javax:javaee-api:7.0")
    ktlintCfg("com.pinterest:ktlint:0.37.2")
//  detektPlugins("io.gitlab.arturbosch.detekt:detekt-formatting:1.0.0-RC13")
}

plugins {
    kotlin("jvm") version "1.3.72"
    application
    java
    id("org.jetbrains.dokka") version "0.10.0"
    id("io.gitlab.arturbosch.detekt") version "1.10.0"
    id("com.github.sherter.google-java-format") version "0.8"
    id("com.github.johnrengelman.shadow") version "6.0.0"
//  checkstyle
    war
//  id("org.gretty") version "2.3.1"
    id("org.gretty") version "3.0.1"
    jacoco
}

application {
    mainClassName = "com.fujitsu.labs.transe.example.Example1Kt"
}

tasks {
    "wrapper"(Wrapper::class) {
        distributionType = Wrapper.DistributionType.ALL
    }

    withType<Jar> {
        manifest {
            attributes(mapOf("Main-Class" to application.mainClassName))
        }
    }
}


val ktlint by tasks.creating(JavaExec::class) {
    group = "verification"
    main = "com.pinterest.ktlint.Main"
    classpath = ktlintCfg
    args("--verbose", "--reporter=plain", "--reporter=checkstyle,output=$buildDir/reports/ktlint.xml", "src/main/kotlin/**/*.kt")

}


val ktlintFormat by tasks.creating(JavaExec::class) {
    group = "formatting"
    main = "com.pinterest.ktlint.Main"
    classpath = ktlintCfg
    args("-F", "src/**/*.kt")

}


val dokka by tasks.getting(org.jetbrains.dokka.gradle.DokkaTask::class) {
    outputDirectory = "$buildDir/javadoc"
    configuration {
        jdkVersion = 8
        noStdlibLink = true
    }
}

val dokkaJavaDoc by tasks.creating(org.jetbrains.dokka.gradle.DokkaTask::class) {
    outputFormat = "javadoc"
    outputDirectory = "$buildDir/javadoc"
    configuration {
        jdkVersion = 8
        noStdlibLink = true
    }
}

detekt {
    input = files("src/main/kotlin", "src/test/kotlin")
//  config = files(projectDir.resolve("detekt-config.yml"))
}

gretty {
    servletContainer = "jetty9.4"
    httpPort = 8989
}

tasks.getByName<Test>("test") {
    testLogging {
        exceptionFormat = TestExceptionFormat.FULL
        showStandardStreams = true
    }
    maxHeapSize = "12G"
}

jacoco {
    toolVersion = "0.8.4"
}

tasks.jacocoTestReport {
    reports {
        html.isEnabled = true
        xml.isEnabled = true
    }
}

tasks.withType<JacocoReport> {
    dependsOn("test")
    executionData(tasks.withType<Test>())
    classDirectories.setFrom(files(listOf("build/classes/kotlin/main")))
    // setClassDirectories(files(listOf("build/classes/kotlin/main")))
    //  sourceDirectories = files(listOf("src/main/java", "src/main/kotlin"))
}

val compileKotlin: org.jetbrains.kotlin.gradle.tasks.KotlinCompile by tasks
compileKotlin.kotlinOptions.jvmTarget = "1.8"
