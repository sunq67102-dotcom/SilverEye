import java.util.Properties

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
}

val keystorePropsFile = rootProject.file("keystore.properties")
val keystoreProps = Properties().apply {
    if (keystorePropsFile.exists()) {
        keystorePropsFile.inputStream().use { load(it) }
    }
}
val hasReleaseSigning = keystorePropsFile.exists() &&
    !keystoreProps.getProperty("storeFile").isNullOrBlank() &&
    rootProject.file(keystoreProps.getProperty("storeFile")).exists()

android {
    namespace = "com.silvereye.app"
    compileSdk {
        version = release(37) {
            minorApiLevel = 1
        }
    }

    defaultConfig {
        applicationId = "com.silvereye.app"
        minSdk = 31
        targetSdk = 36
        versionCode = 10
        versionName = "3.5.0-silentlens"

        ndk {
            // 覆盖主流真机 arm64-v8a 与常见模拟器 x86_64
            abiFilters += listOf("arm64-v8a", "x86_64")
        }
    }

    signingConfigs {
        if (hasReleaseSigning) {
            create("release") {
                storeFile = rootProject.file(keystoreProps.getProperty("storeFile"))
                storePassword = keystoreProps.getProperty("storePassword")
                keyAlias = keystoreProps.getProperty("keyAlias")
                keyPassword = keystoreProps.getProperty("keyPassword")
                enableV1Signing = true
                enableV2Signing = true
                enableV3Signing = true
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            if (hasReleaseSigning) {
                signingConfig = signingConfigs.getByName("release")
            }
        }
        debug {
            isMinifyEnabled = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    // 所有内置模型零压缩打包进 APK，支持快速拷贝/mmap，缩短冷启动时间
    androidResources {
        noCompress += listOf("onnx", "ort", "txt", "json", "mvn", "bin")
    }

    packaging {
        jniLibs {
            useLegacyPackaging = false
        }
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
        }
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
    }
}

dependencies {
    val composeBom = platform("androidx.compose:compose-bom:2026.09.00")
    implementation(composeBom)
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.7")
    implementation("androidx.activity:activity-compose:1.13.0")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-graphics")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-extended")
    implementation("androidx.compose.foundation:foundation")
    implementation("androidx.compose.animation:animation")
    // 升级至支持 Android 15/16 16KB 页面对齐版本，彻底消除系统兼容性弹窗
    implementation("androidx.graphics:graphics-path:1.0.1")

    // Glasmio 0.1.7：官方 Android Jetpack Compose 液态玻璃交互层与动效管线
    implementation("io.github.neoruaa.glasmio:glasmio-core:0.1.7")
    implementation("io.github.neoruaa.glasmio:glasmio-glass:0.1.7")
    implementation("io.github.neoruaa.glasmio:glasmio-ui:0.1.7")
    implementation("io.github.neoruaa.glasmio:glasmio-icons:0.1.7")

    // 统一底层推理引擎（1.22.0 原生支持 16KB 页面对齐）
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.22.0")

    // Media3 ExoPlayer：用于类抖音上下滑本机短视频连续播放与实时检测
    implementation("androidx.media3:media3-exoplayer:1.5.1")
    implementation("androidx.media3:media3-ui:1.5.1")

    // 协程与 JSON 序列化（读取校准配置 & 导出开发者实验日志）
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
    implementation("com.google.code.gson:gson:2.11.0")

    // JVM 本地单元测试（验证感官代偿映射、无级震动波形与高危词高亮）
    testImplementation("junit:junit:4.13.2")
}
