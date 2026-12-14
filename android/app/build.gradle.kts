plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "com.silvereye.app"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.silvereye.app"
        minSdk = 29
        targetSdk = 35
        versionCode = 2
        versionName = "2.0.0-base"

        ndk {
            // 覆盖主流真机 arm64-v8a 与常见模拟器 x86_64
            abiFilters += listOf("arm64-v8a", "x86_64")
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
        }
        debug {
            isMinifyEnabled = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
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
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
        }
    }
}

dependencies {
    val composeBom = platform("androidx.compose:compose-bom:2024.12.01")
    implementation(composeBom)
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.7")
    implementation("androidx.activity:activity-compose:1.9.3")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-graphics")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-extended")
    implementation("androidx.compose.foundation:foundation")

    // 统一底层推理引擎（SilverEye-Base v2 四子图 + PP-OCRv4 + Paraformer-zh-small 零冲突共用一份 libonnxruntime.so）
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")

    // Media3 ExoPlayer：用于类抖音上下滑本机短视频连续播放与实时检测
    implementation("androidx.media3:media3-exoplayer:1.5.1")
    implementation("androidx.media3:media3-ui:1.5.1")

    // 协程与 JSON 序列化（读取校准配置 & 导出开发者实验日志）
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
    implementation("com.google.code.gson:gson:2.11.0")
}
