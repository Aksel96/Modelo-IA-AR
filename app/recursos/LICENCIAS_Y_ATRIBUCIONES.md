# Licencias y atribuciones (req. 5.1)

Versión final para la entrega (29-nov-2026). Las versiones de la app son las fijadas en `app/android/gradle/libs.versions.toml`.

## Recursos propios del equipo

| Recurso | Origen | Licencia |
|---|---|---|
| Modelo `detector_m9.tflite` + `labels_m9.txt` (SSD-MobileNetV2 entrenado desde cero, Run 9) | Entrenado por el equipo, sin pesos preentrenados | MIT (`LICENSE` en la raíz) |
| Fotografías del dataset (1,410 fotos) y sus anotaciones YOLO | Tomadas y etiquetadas por el equipo | Del equipo. Se entregan en un `.zip` aparte, no en el repositorio |
| Catálogo (`catalogo.json`) y textos de la interfaz | Redacción propia | MIT |
| Código de entrenamiento, evaluación y app | Propio | MIT |

## Imágenes de terceros usadas en el entrenamiento: COCO 2017

- **595 imágenes de fondo** (`fondo_001…595.jpg`, sin objetos de las 5 clases) tomadas de **COCO 2017 train**. Se usaron solo para entrenar el modelo; no van dentro de la app.
- **Atribución**: Lin, T.-Y. *et al.*, "Microsoft COCO: Common Objects in Context", ECCV 2014. <https://cocodataset.org>
- Las anotaciones de COCO tienen licencia **CC BY 4.0**. Cada imagen conserva la licencia Creative Commons de Flickr que le asignó su autor.
- Licencias de las 595 imágenes:

  | Licencia | Imágenes |
  |---|---|
  | CC BY-NC-SA 2.0 | 167 |
  | CC BY-NC-ND 2.0 | 144 |
  | CC BY 2.0 | 110 |
  | CC BY-NC 2.0 | 83 |
  | CC BY-SA 2.0 | 57 |
  | CC BY-ND 2.0 | 33 |
  | Sin restricciones de copyright conocidas | 1 |

- La lista completa (archivo local, identificador de COCO, licencia, URL de Flickr y URL de COCO) está en `fondo_mapeo.csv`. Ese archivo va en el `.zip` del dataset, junto con las imágenes.
- **Uso**: académico y no comercial. Las imágenes se entregan sin modificar; el redimensionado solo ocurre en memoria durante el entrenamiento.

## Bibliotecas de terceros

| Componente | Versión | Uso | Licencia |
|---|---|---|---|
| SceneView para Android (`io.github.sceneview:arsceneview`) | 4.74.0 | Escena de RA y panel 3D | Apache 2.0 |
| ARCore SDK for Android (`com.google.ar:core`) | dependencia de SceneView | Seguimiento, planos, profundidad, anclas | Apache 2.0 (SDK). El servicio Google Play Services para RA se rige por los términos de Google |
| Filament | dependencia de SceneView | Motor de renderizado | Apache 2.0 |
| LiteRT (`com.google.ai.edge.litert:litert`) | 2.4.0 | Inferencia local del `.tflite` | Apache 2.0 |
| Jetpack Compose (BOM), activity-compose | 2026.09.00, 1.13.0 | Interfaz | Apache 2.0 |
| Kotlin, Android Gradle Plugin | 2.4.21, 9.5.3 | Lenguaje y compilación | Apache 2.0 |
| TensorFlow / Keras (entrenamiento, fuera de la app) | TF 2.21–2.22, Keras 3 (ver `requirements.txt`) | Entrenamiento y exportación | Apache 2.0 |
| MobileNetV2 (arquitectura de `keras.applications`, **sin pesos**) | — | Backbone del detector | Apache 2.0 (código de Keras). No se usan pesos de ImageNet |
| NumPy, Pillow (entrenamiento) | ver `requirements.txt` | Datos | BSD-3-Clause, MIT-CMU (HPND) |

Texto de la licencia Apache 2.0: <https://www.apache.org/licenses/LICENSE-2.0>.

## Avisos obligatorios

- **ARCore**: la app muestra en la pantalla principal el aviso `aviso_arcore` ("Esta aplicación usa Google Play Services para RA (ARCore), proporcionado por Google LLC y sujeto a la Política de Privacidad de Google.").
- La app no tiene pantalla "Acerca de". Las licencias de terceros se documentan aquí y en `app/README.md`.
