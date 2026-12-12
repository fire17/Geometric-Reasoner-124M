plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

kotlin {
    compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) }
}

android {
    namespace = "dev.fire17.geometric"
    compileSdk = 36

    defaultConfig {
        applicationId = "dev.fire17.geometric"
        minSdk = 26
        targetSdk = 35
        versionCode = (project.findProperty("versionCode") as String?)?.toInt() ?: 1
        versionName = (project.findProperty("versionName") as String?) ?: "0.1.0"
        // ONNX Runtime ships native libs per ABI. Phones are arm64 (default). The emulator test
        // workflow builds a separate x86_64 APK with -Pabi=x86_64.
        val abi = (project.findProperty("abi") as String?) ?: "arm64-v8a"
        ndk { abiFilters += abi.split(",").map { it.trim() } }
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    // One stable release key (from CI secrets) so every new APK installs OVER the old one.
    // Without it (local / tests workflow) we fall back to the debug key.
    val ksFile = System.getenv("ANDROID_KEYSTORE_FILE")?.let { file(it) }?.takeIf { it.exists() }
    signingConfigs {
        if (ksFile != null) {
            create("stable") {
                storeFile = ksFile
                storePassword = System.getenv("ANDROID_KEYSTORE_PASSWORD")
                keyAlias = System.getenv("ANDROID_KEY_ALIAS") ?: "geometric"
                keyPassword = System.getenv("ANDROID_KEYSTORE_PASSWORD")
                storeType = "PKCS12"
            }
        }
    }

    buildTypes {
        getByName("release") {
            isMinifyEnabled = false
            signingConfig = if (ksFile != null) signingConfigs.getByName("stable") else signingConfigs.getByName("debug")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures { compose = true }

    // Model files are large and read as raw files: keep them uncompressed in the APK.
    androidResources { noCompress += listOf("onnx", "bin") }

    packaging { resources.excludes += setOf("/META-INF/{AL2.0,LGPL2.1}") }

    testOptions { unitTests.isReturnDefaultValues = true }

    // Release CI builds must be fast: no lint-vital pass in assembleRelease.
    lint { checkReleaseBuilds = false; abortOnError = false }

    // Instrumented tests read golden_tokens.json / pairs.json from the test APK's assets.
    sourceSets.getByName("androidTest").assets.srcDir("src/test/resources")
}

dependencies {
    val composeBom = platform("androidx.compose:compose-bom:2026.06.01")
    implementation(composeBom)
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.foundation:foundation")
    implementation("androidx.activity:activity-compose:1.13.0")
    implementation("androidx.core:core-ktx:1.18.0")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.10.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.11.0")
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.11.0")
    // Pinned: matches the onnxruntime used by tools/parity.py (1.32.0).
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")

    testImplementation("junit:junit:4.13.2")
    androidTestImplementation("androidx.test.ext:junit:1.3.0")
    androidTestImplementation("androidx.test:runner:1.7.0")
}
