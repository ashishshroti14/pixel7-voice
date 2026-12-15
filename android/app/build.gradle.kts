plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

// Optional external build directory (e.g. PIXELVOICE_BUILD_DIR) to keep heavy APK intermediates off small OS drives
System.getenv("PIXELVOICE_BUILD_DIR")?.takeIf { it.isNotBlank() }?.let { extDir ->
    layout.buildDirectory.set(file("$extDir/app"))
}

android {
    namespace = "com.pixelvoice"
    compileSdk = 34
    ndkVersion = "27.2.12479018"

    lint {
        checkReleaseBuilds = false
        abortOnError = false
    }

    androidResources {
        noCompress += listOf("pvox", "wav")
    }

    defaultConfig {
        applicationId = "com.pixelvoice"
        minSdk = 31
        targetSdk = 34
        versionCode = 1
        versionName = "1.0.0"

        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("debug")
        }
        debug {
            isDebuggable = true
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
    testImplementation("junit:junit:4.13.2")
}
