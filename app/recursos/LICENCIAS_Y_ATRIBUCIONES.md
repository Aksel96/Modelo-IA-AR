# Licencias y atribuciones (borrador, req. 5.1)

> Se completará con las versiones exactas al fijar las dependencias (etapa 1) y se verificará con el archivo de licencia de cada proyecto antes de la entrega.

## Recursos propios del equipo
| Recurso | Origen | Licencia |
|---|---|---|
| Modelo `detector_m6.tflite` (SSD-MobileNetV2 entrenado desde cero) | Entrenado por el equipo; sin pesos preentrenados | MIT (`LICENSE` en la raíz) |
| Dataset (1,410 fotos y anotaciones YOLO) | Fotografías tomadas por el equipo | Del equipo; se entrega como `.zip`, no está en el repositorio |
| Catálogo (`catalogo.json`) y textos de la interfaz | Redacción propia | MIT |
| Código de entrenamiento, evaluación y app | Propio | MIT |

Versiones fijadas en la etapa 1 (`app/android/gradle/libs.versions.toml`):
- SceneView `arsceneview` 4.74.0, Apache 2.0 (declarada en su `gradle.properties`).
- AGP 9.5.3, Kotlin 2.4.21, Compose BOM 2026.09.00, activity-compose 1.13.0, Gradle 9.9.2.
- ARCore y Filament llegan como dependencias transitivas de SceneView.

## Bibliotecas de terceros previstas
| Componente | Uso | Licencia (a verificar con la versión fijada) |
|---|---|---|
| ARCore SDK for Android (`com.google.ar:core`) | Seguimiento espacial, planos, profundidad, anclas | Apache 2.0 (SDK). El servicio Google Play Services for AR se rige por los términos de Google |
| SceneView para Android (`io.github.sceneview:arsceneview`) | Renderizado del panel 3D sobre ARCore | Apache 2.0 |
| Filament (dependencia de SceneView) | Motor de renderizado | Apache 2.0 |
| LiteRT / TensorFlow Lite | Inferencia local del `.tflite` | Apache 2.0 |
| AndroidX / Jetpack, Kotlin | Base de la app | Apache 2.0 |
| TensorFlow / Keras (entrenamiento, fuera de la app) | Entrenamiento y exportación | Apache 2.0 |
| MobileNetV2 (arquitectura de `keras.applications`, **sin pesos**) | Backbone del detector | Apache 2.0 (código de Keras); no se usan pesos de ImageNet |

## Avisos obligatorios
- **ARCore:** las apps que usan Google Play Services para RA deben informar al usuario. Se muestra el texto `app.aviso_arcore` de `textos_ui.json` en la pantalla de inicio y en "Acerca de". El texto exacto se verificará con la documentación vigente de ARCore en la etapa 1.
- Se incluirán los archivos `LICENSE`/`NOTICE` de las dependencias Apache 2.0 en la sección de licencias de la app y en el README.
