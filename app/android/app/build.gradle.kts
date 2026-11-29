import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.compose.compiler)
}

android {
    namespace = "com.detectorra.app"
    compileSdk = 37

    defaultConfig {
        applicationId = "com.detectorra.app"
        minSdk = 24
        targetSdk = 36
        versionCode = 1
        versionName = "0.1-etapa1"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_21
        targetCompatibility = JavaVersion.VERSION_21
    }

    buildFeatures {
        compose = true
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(JvmTarget.JVM_21)
    }
}

dependencies {
    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.compose.ui)
    implementation(libs.androidx.compose.material3)
    implementation(libs.androidx.activity.compose)
    implementation(libs.arsceneview)
    implementation(libs.litert)
    implementation(libs.androidx.exifinterface)
}

// El modelo y los recursos se copian desde su ubicación única en el repositorio (sin duplicarlos en git):
// archivo/detector_m9.tflite, archivo/labels_m9.txt, app/recursos/catalogo.json y config_inferencia.json.
// Al cambiar de modelo, actualizar también "modelo" en config_inferencia.json (archivo, sha256, etiquetas).
// Sync (no Copy): elimina de la carpeta generada los archivos que ya no están en la lista (p. ej. un modelo anterior).
val copiarRecursosApp = tasks.register<Sync>("copiarRecursosApp") {
    from(
        rootProject.file("../../archivo/detector_m9.tflite"),
        rootProject.file("../../archivo/labels_m9.txt"),
        rootProject.file("../recursos/catalogo.json"),
        rootProject.file("../recursos/config_inferencia.json"),
    )
    into(layout.buildDirectory.dir("generated/recursos_app"))
}
android.sourceSets.getByName("main").assets.srcDir("build/generated/recursos_app")
tasks.named("preBuild") { dependsOn(copiarRecursosApp) }
