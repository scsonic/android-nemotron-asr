plugins {
    id("com.android.application")
}

android {
    namespace = "com.scsonic.multihotasr"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.scsonic.nemotronasr"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "1.0.0"

        // Strictly arm64-v8a only (for Google Play ARM64 release)
        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    signingConfigs {
        create("release") {
            storeFile = file("../keystore/multihotasr-release.jks")
            storePassword = System.getenv("KEYSTORE_PASSWORD") ?: "scsonic2026"
            keyAlias = "multihotasr"
            keyPassword = System.getenv("KEY_PASSWORD") ?: "scsonic2026"
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            signingConfig = signingConfigs.getByName("release")
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
        debug {
            applicationIdSuffix = ".debug"
        }
    }

    bundle {
        abi {
            enableSplit = true
        }
    }

    androidResources {
        noCompress += listOf("onnx", "wav", "txt")
    }

    assetPacks += listOf(":model_pack")

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

dependencies {
    implementation(project(":asr-sdk"))
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
    implementation("androidx.constraintlayout:constraintlayout:2.2.0")
    implementation("androidx.core:core:1.15.0")
}
