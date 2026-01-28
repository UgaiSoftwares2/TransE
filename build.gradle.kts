import com.github.jengelman.gradle.plugins.shadow.tasks.ShadowJar
import io.gitlab.arturbosch.detekt.Detekt
import org.gradle.api.tasks.Copy
import org.jetbrains.kotlin.gradle.dsl.JvmTarget
import org.jlleitschuh.gradle.ktlint.reporter.ReporterType

repositories {
    mavenCentral()
}

dependencies {
    implementation("commons-cli:commons-cli:1.11.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.10.2")
    compileOnly("jakarta.servlet:jakarta.servlet-api:6.1.0")
    testImplementation("jakarta.servlet:jakarta.servlet-api:6.1.0")
    implementation("org.glassfish.jersey.containers:jersey-container-servlet:4.0.0")
    implementation("org.glassfish.jersey.media:jersey-media-json-jackson:4.0.1")
    implementation("org.glassfish.jersey.inject:jersey-hk2:4.0.1")
    implementation("org.glassfish.jersey.media:jersey-media-multipart:4.0.1")
    implementation("com.fasterxml.jackson.jaxrs:jackson-jaxrs-json-provider:2.21.0")
    implementation("io.swagger.core.v3:swagger-jaxrs2:2.2.41")
    implementation("io.swagger.core.v3:swagger-jaxrs2-servlet-initializer:2.2.41")
//  implementation(kotlin("stdlib-jdk8"))
    implementation("org.nd4j:nd4j-native-platform:0.9.1")
    implementation("com.opencsv:opencsv:5.12.0")
    implementation("org.apache.jena:jena-core:5.6.0")
    implementation("org.apache.jena:jena-arq:5.6.0")
    implementation("io.github.oshai:kotlin-logging-jvm:5.1.0")
    implementation("org.slf4j:slf4j-api:2.0.17")
    implementation("ch.qos.logback:logback-classic:1.5.6")
    implementation("com.github.haifengl:smile-core:4.4.2")
    implementation("com.github.haifengl:smile-kotlin:4.4.2")
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.assertj:assertj-core:3.27.6")
    testImplementation("com.nhaarman.mockitokotlin2:mockito-kotlin:2.2.0")
}

plugins {
    kotlin("jvm") version "2.3.0"
    application
    java
    id("org.jetbrains.dokka") version "2.1.0"
    id("io.gitlab.arturbosch.detekt") version "1.23.8"
    id("com.gradleup.shadow") version "9.3.1"
    id("com.github.jk1.dependency-license-report") version "3.0.1"
    id("com.diffplug.spotless") version "8.1.0"
    id("com.github.spotbugs") version "6.4.8"
    id("org.jlleitschuh.gradle.ktlint") version "14.0.1"
    id("org.gretty") version "5.0.1"
//  checkstyle
    war
    jacoco
}

application {
    mainClass.set("com.fujitsu.labs.transe.example.Example1Kt")
}

tasks {
    "wrapper"(Wrapper::class) {
        distributionType = Wrapper.DistributionType.ALL
    }

    withType<Copy> {
        duplicatesStrategy = DuplicatesStrategy.EXCLUDE
    }
    withType<Jar> {
        manifest {
            attributes(mapOf("Main-Class" to application.mainClass))
        }
    }

    compileKotlin {
        compilerOptions.jvmTarget = JvmTarget.JVM_21
        doLast { println("Finished compiling Kotlin source code") }
    }

    compileTestKotlin {
        compilerOptions.jvmTarget = JvmTarget.JVM_21
        doLast { println("Finished compiling Kotlin Test source code") }
    }

    compileJava {
        options.encoding = "UTF-8"
        options.compilerArgs.addAll(listOf("-Xlint:deprecation"))
        sourceCompatibility = "21"
        targetCompatibility = "21"
    }

    compileTestJava {
        options.encoding = "UTF-8"
        options.compilerArgs.addAll(listOf("-Xlint:deprecation"))
        sourceCompatibility = "21"
        targetCompatibility = "21"
    }

    jacocoTestReport {
        reports {
            xml.required.set(false)
            csv.required.set(false)
//            html.outputLocation.set(layout.buildDirectory.dir("jacocoHtml"))
        }
    }

    withType<JacocoReport> {
        dependsOn("test")
        executionData(withType<Test>())
        classDirectories.setFrom(files(listOf("build/classes/kotlin/main")))
        //  sourceDirectories = files(listOf("src/main/java", "src/main/kotlin"))
        sourceDirectories.setFrom(files(listOf("src/main/java", "src/main/kotlin")))
    }

    dokkaHtml.configure {
        dokkaSourceSets {
            configureEach {
                jdkVersion.set(21)
                noStdlibLink.set(true)
            }
        }
    }

    dokkaJavadoc.configure {
        dokkaSourceSets {
            configureEach {
                jdkVersion.set(21)
                noStdlibLink.set(true)
            }
        }
    }

    test {
        testLogging {
//            exceptionFormat = TestExceptionFormat.FULL
            showStandardStreams = true
        }
    }

    withType<Detekt>().configureEach {
        // Target version of the generated JVM bytecode. It is used for type resolution.
        jvmTarget = "11"
        reports {
            // observe findings in your browser with structure and code snippets
            html.required.set(true)
            // checkstyle like format mainly for integrations like Jenkins
            xml.required.set(true)
            // similar to the console output, contains issue signature to manually edit baseline files
            txt.required.set(true)
            // standardized SARIF format (https://sarifweb.azurewebsites.net/) to support integrations
            // with Github Code Scanning
            sarif.required.set(true)
        }
    }

    withType<ShadowJar> {
        manifest {
            attributes["Main-Class"] = application.mainClass
        }
    }
}

ktlint {
    verbose.set(true)
    outputToConsole.set(true)
    coloredOutput.set(true)
    reporters {
        reporter(ReporterType.CHECKSTYLE)
        reporter(ReporterType.JSON)
        reporter(ReporterType.HTML)
    }
    filter {
        exclude("**/style-violations.kt")
    }
}

detekt {
    source.from(files("src/main/kotlin"))
    buildUponDefaultConfig = true // preconfigure defaults
    allRules = false // activate all available (even unstable) rules.
    // point to your custom config defining rules to run, overwriting default behavior
    config.from(files("$projectDir/config/detekt/detekt.yml"))
//    baseline = file("$projectDir/config/baseline.xml") // a way of suppressing issues before introducing detekt
}

gretty {
    servletContainer = "jetty11"
}

jacoco {
    toolVersion = "0.8.13"
}

spotbugs {
    ignoreFailures.set(true)
}

spotless {
    java {
        target("src/*/java/**/*.java")
        targetExclude("src/jte-classes/**/*.java", "jte-classes/**/*.java")
        // Use the default importOrder configuration
        importOrder()
        removeUnusedImports()

        // Choose one of these formatters.
        googleJavaFormat("1.28.0") // has its own section below
        formatAnnotations() // fixes formatting of type annotations, see below
    }
}
