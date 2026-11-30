# Bitácora de desarrollo de la aplicación (RA)

Registro del desarrollo de la aplicación móvil que usa el detector. Es independiente de `BITACORA_REENTRENAMIENTO.md`, que documenta solo el modelo; aquí no se registran entrenamientos ni experimentos del modelo.

**Responsable del desarrollo:** el asistente de IA (ver `DeclaracionUsoIA.md`), con revisión y aprobación del usuario antes de aplicar cada cambio.
**Convención:** cada entrada lleva fecha, qué se hizo, por qué, qué se verificó y qué queda pendiente. Se distinguen hechos verificados de supuestos.

## Insumos del modelo (fijos; vienen del repositorio del modelo)
- `archivo/detector_m6.tflite`: Run 6 cuantizado, 3.18 MB, SHA256 `634d326066df46a40ff8b400882845f778b912a408cb0af6cbc78f7a9e2f399f`; mAP@0.5 = 0.877 en val (bitácora del modelo §14.15).
- `archivo/labels_m6.txt`: `fondo, boligrafo, laptop, libro, moneda, mouse` (línea N = índice N de `scores`).
- Contrato de inferencia:
  - entrada `[1,256,256,3]` float32 RGB en [0,1], imagen **orientada**, reescalada a 256×256 sin conservar proporción;
  - salidas `scores [1,2046,6]` y `boxes [1,2046,4]` (ymin, xmin, ymax, xmax normalizadas), identificadas por **shape**;
  - posprocesado por clase 1..5: score ≥ 0.5 y NMS con IoU 0.45.

---

## Entradas

### 2026-11-25: creación de la estructura
- Creados `app/` (raíz del desarrollo), esta bitácora y `app/PLAN_DESARROLLO.md` (plan preliminar).
- Creado `RecursosMD/Contexto de proyecto.md` (vacío, ignorado por git) para que el usuario copie el contexto completo del proyecto: intención y entregables.
- `.gitignore`: añadido `/RecursosMD/`; se corrigió un comentario obsoleto. El dataset nunca se sube al repositorio: se entrega aparte como `.zip`.
- Pendiente: leer el contexto del proyecto y cerrar el plan con el usuario antes de escribir código.

### 2026-11-25: contexto leído, plan cerrado para aprobación, catálogo (borrador)
- Leído `RecursosMD/Contexto de proyecto.md`. Requisitos clave para la app:
  - RA espacial con ancla real (3.6);
  - asociación detección → ancla (3.7);
  - catálogo (3.8);
  - interfaz (3.9);
  - umbral configurable (3.4);
  - inferencia local (3.5);
  - ≥ 10 pruebas funcionales con latencias (3.10 B);
  - prueba de viabilidad del ancla (precaución 12).
- `app/PLAN_DESARROLLO.md` reescrito: Android nativo (Kotlin + ARCore + SceneView + LiteRT), etapas 0–7. Pendiente: tu aprobación y el modelo de dispositivo.
- **Etapa 0, catálogo**: `app/recursos/catalogo.json` con las 5 fichas.
  - Cada ficha tiene nombre, descripción, función principal y 3 características; `id` e `indice_modelo` coinciden con `labels_m6.txt`.
  - Verificado con un script: descripciones de 49, 48, 49, 52 y 52 palabras (requisito: 30–60) y 3 características por ficha (requisito: ≥ 2).
  - Pendiente: tu revisión del texto.

### 2026-11-25: ajustes del equipo, dispositivo y cuestionario
- **Ajustes del equipo** (registrados en `RecursosMD/Contexto de proyecto.md`, marcados con [Ajuste]):
  - el modelo se entrena desde cero (fe de erratas del enunciado sobre la transferencia de aprendizaje);
  - no se entrega el conjunto de prueba independiente;
  - el dataset solo se entrega como `.zip`;
  - los ejemplos y el análisis de errores salen de la app funcionando.
- **Dispositivo**: Motorola moto g34 5G. Verificado en la lista oficial de ARCore (developers.google.com/ar/devices): "Supports Depth API".
- **Catálogo**: la moneda se describe ahora como peso mexicano (54 palabras, dentro de 30–60).
- **Cuestionario**:
  - un solo panel;
  - el panel muestra la ficha completa y siempre mira a la cámara;
  - entregables a mi cargo: diagrama de arquitectura, README y licencias, y reporte en LaTeX por bloques a petición (la portada la hace el equipo).
- El plan añade un botón de captura de evidencia para el reporte.

### 2026-11-25: tecnología y catálogo aprobados; recursos de la etapa 0
- **Aprobado por el usuario**: la tecnología (Android nativo, Kotlin + ARCore + SceneView + LiteRT) y `catalogo.json`.
- **Nuevos recursos en `app/recursos/`** (los JSON se validaron cargándolos):
  - `textos_ui.json`: textos de inicio, detección, umbral, selección, panel (colocar, reemplazar, eliminar), captura de evidencia, mensajes de estado y error (sin detección, confianza baja, selección perdida, sin superficie con colocación manual, seguimiento perdido o recuperado con sus causas) y errores de arranque (permiso de cámara, ARCore, modelo, catálogo). Incluye el aviso de uso de ARCore.
  - `config_inferencia.json`: contrato del modelo (SHA256, entrada, salidas por shape) y parámetros por defecto (umbral 0.5, ajustable entre 0.2 y 0.9; NMS 0.45; máximo 20 detecciones).
  - `LICENCIAS_Y_ATRIBUCIONES.md`: borrador. Recursos propios y bibliotecas previstas (todas Apache 2.0, por verificar con las versiones fijadas) y avisos obligatorios.
- Pendiente: la revisión del usuario. Después, la etapa 1 (viabilidad de ARCore en el moto g34 5G).

### 2026-11-25: textos aprobados, licencia MIT, etapa 1 (viabilidad del ancla) compilada
- **Aprobado por el usuario**: `textos_ui.json`. Licencia **MIT** para el código, el modelo y los textos (`LICENSE` en la raíz del repositorio; el titular es "Equipo del proyecto Modelo-IA-AR", a falta de los nombres).
- **Entorno de Windows (verificado)**: Android SDK en `%LOCALAPPDATA%\Android\Sdk` (platform-tools, build-tools 36/37), JDK 21.0.11 y `adb` 1.0.41. Android Studio no aparece en la ruta habitual. Gradle 9.9.2 se descargó (SHA256 verificado) solo para generar el wrapper; la compilación usa `gradlew`.
- **Versiones** (consultadas en Maven el 2026-11-25):
  - SceneView 4.74.0. Su documentación exige compileSdk 37, AGP ≥ 9.4, Kotlin ≥ 2.3 y JVM 21.
  - AGP 9.5.3, Kotlin 2.4.21, Gradle 9.9.2.
  - Se replica la configuración del propio repositorio de SceneView: `android.builtInKotlin=false`, `android.newDsl=false` y plugin `kotlin-android` explícito.
  - Compose BOM 2026.09.00, porque el 2026.11.01 exige compileSdk 37.1. Primera compilación fallida por eso; corregido.
  - AGP descargó la plataforma android-37 automáticamente.
- **Proyecto `app/android/`** (paquete `com.detectorra.app`, minSdk 24, ARCore obligatorio en el manifiesto). `MainActivity.kt` implementa:
  - `ARSceneView` con renderizado de planos y Depth API si el dispositivo la admite (AUTOMATIC).
  - Detección de planos horizontales y verticales.
  - Toque → `frame.hitTest` sobre un plano (dentro del polígono), un DepthPoint o un Point con normal estimada → `createAnchor` → `AnchorNode` con un cubo azul de 10 cm (elemento genérico).
  - Un solo ancla: tocar otra vez la reemplaza; botón "Eliminar panel".
  - Mensajes de seguimiento por causa, estado del ancla (TRACKING/PAUSED/STOPPED) y aviso de ARCore.
- **Verificado**: `gradlew assembleDebug` → BUILD SUCCESSFUL; `app-debug.apk` de 48.7 MB (incluye las bibliotecas nativas de Filament y ARCore). **No probado en el dispositivo**: no había ningún teléfono conectado por `adb`.
- Pendiente: instalar en el moto g34 5G y validar la viabilidad (planos, ancla estable al moverse, pérdida y recuperación, eliminar y reemplazar).

### 2026-11-25: etapa 1 validada en el dispositivo
- **Prueba del usuario** en el moto g34 5G (APK instalado a mano): funciona bien y la considera más que adecuada. **Etapa 1 aprobada** (viabilidad del seguimiento espacial y del ancla, precaución 12).
- **Observaciones del usuario**:
  - (a) el cubo no se mantiene del todo en su sitio (deriva leve);
  - (b) en algunas superficies costó dejarlo visible.
- **Posibles causas, sin verificar** (se revisarán en la etapa 5):
  - (a) deriva normal del seguimiento de ARCore. Puede mejorar si se ancla sobre planos ya consolidados y no sobre puntos sueltos.
  - (b) el `AnchorNode` solo se muestra con el ancla en TRACKING (según el ejemplo de SceneView, se oculta en PAUSED), o la oclusión por profundidad lo tapa, o el toque no encuentra superficie válida.

### 2026-11-25: etapa 2 (inferencia offline en el dispositivo), compilada
- **Referencia en Python** (`app/herramientas/referencia_offline.py`; `.venv` de Windows, `APLICAR_EXIF=1`, mismo cargador que el entrenamiento y el `.tflite` entregado):
  - 5 imágenes de val, una por clase. Se eligen las que tienen ≥ 2 objetos y, para moneda y laptop, las que tienen rotación EXIF (6 y 3). Libro no tiene ninguna con ≥ 2 objetos, así que se usa la primera.
  - Posprocesado de la app: score ≥ 0.5, NMS por clase 0.45, máximo 20 detecciones.
  - Resultado:
    - `boligrafo_094` (8 GT): 2 detecciones (0.80, 0.55);
    - `laptop_032` (EXIF 3): 1 (0.58);
    - `libro_003`: 1 (0.86);
    - `moneda_003` (EXIF 6, 5 GT): 5 (1.00 a 0.78);
    - `mouse_004` (3 GT): 1 (0.64).
  - Se escribe en `app/android/app/src/debug/assets/pruebas/`: `referencia.json` y copias de los JPEG originales. La carpeta está en `.gitignore` (verificado con `git check-ignore`): el dataset no entra en git y solo va en el APK de depuración.
- **App**:
  - `Detector.kt`: LiteRT 2.4.0 con la API clásica `org.tensorflow.lite.Interpreter` (confirmada en el AAR), 4 hilos de CPU.
    - El modelo se lee de assets y se calcula su SHA256.
    - Salidas identificadas por shape.
    - Preprocesado: `createScaledBitmap` bilineal a 256×256 sin conservar proporción, RGB en [0,1].
    - NMS por clase con los parámetros de `config_inferencia.json`.
  - `Imagenes.kt`: orientación EXIF con `androidx.exifinterface`; las 8 orientaciones equivalen a `exif_transpose`.
  - `PruebaOffline.kt`: botón "Prueba offline del modelo (etapa 2)", que solo aparece si el APK lleva las pruebas. Muestra:
    - si el SHA256 coincide;
    - si las detecciones coinciden con Python (criterio fijado de antemano: mismo número, IoU ≥ 0.90, |Δscore| ≤ 0.05; tolerancia porque el decodificador JPEG y la redimensión de Android no son idénticos a los de TF);
    - las cajas superpuestas (amarillo Python, cian teléfono);
    - los tiempos de preprocesado e inferencia (mediana de 10 ejecuciones tras 3 de calentamiento).
  - Gradle copia el modelo, las etiquetas, el catálogo y la configuración desde su ubicación única en el repositorio (`archivo/`, `app/recursos/`) a assets generados: no hay copias duplicadas en git.
- **Verificado**: `assembleDebug` BUILD SUCCESSFUL. El APK (81.7 MB) contiene `detector_m6.tflite` (3,180,240 bytes, igual que el archivo), JSON, etiquetas, pruebas y `libLiteRt.so`.
- **Pendiente**: ejecutar la prueba en el moto g34 5G y registrar el resultado y las latencias.

### 2026-11-25: etapa 2, primera prueba en el dispositivo (capturas en `Recursos/`, fuera de git)
- **Resultado en el moto g34 5G**:
  - SHA256 del modelo: coincide.
  - Latencia de inferencia (mediana de 10, CPU con 4 hilos): **34 / 33 / 31 / 30 / 30 ms**.
  - Preprocesado (`createScaledBitmap`): 11–59 ms.
  - **Coincidencia 3/5**:
    - laptop (EXIF 3): IoU 0.988, Δscore 0.027 ✓;
    - libro: IoU 0.958, Δ 0.028 ✓;
    - moneda (EXIF 6): IoU 0.982, Δ 0.009 ✓, con las 5 monedas;
    - bolígrafo ✗: teléfono 0.82 / 0.51 / 0.50 frente a Python 0.80 / 0.55; la segunda caja cambia (IoU 0.401) y aparece una tercera;
    - mouse ✗: aparece una caja extra de mouse con 0.50 que cubre los dos ratones.
- **Lectura**:
  - La orientación EXIF funciona (las dos imágenes rotadas coinciden).
  - Las diferencias aparecen solo en detecciones con score cerca del umbral de 0.5.
  - Hipótesis: diferencias de entrada. `createScaledBitmap` no reproduce `tf.image.resize` (half_pixel_centers, sin antialias), y el decodificador JPEG puede no coincidir.
  - "EXIF 0" en la pantalla significa que la imagen no tiene etiqueta de orientación (ExifInterface devuelve UNDEFINED = 0); se trata igual que 1.
- **Cambios**:
  - (1) `redimensionarComoTF` (Imagenes.kt): bilineal idéntico a `tf.image.resize`, leyendo solo 2 filas de origen por fila de salida. **Verificado** con el mismo algoritmo portado a numpy frente a `tf.image.resize`: diferencia **exactamente 0** en 6 tamaños (4032×3024, 3024×4032, 2048×1536, 480×640, 100×37, 256×256). El `Detector` lo usa ahora; también servirá para la cámara.
  - (2) La referencia guarda el tensor exacto de entrada de Python (`.bin`, float32 [256,256,3]). La app lo pasa por su modelo (control que aísla el modelo del preprocesado) y mide la diferencia de píxeles entre su entrada y la de Python (escala 0–255).
- APK recompilado sin errores. **Pendiente**: repetir la prueba en el dispositivo.

### 2026-11-25: etapa 2, segunda prueba en el dispositivo (capturas en `Recursos/`, fuera de git)
- **Resultado en el moto g34 5G**:
  - SHA256 del modelo: coincide.
  - Latencia de inferencia (mediana): **38 / 30 / 34 / 30 / 30 ms**.
  - Preprocesado con `redimensionarComoTF`: 4–88 ms. Bolígrafo tarda 88 ms (posible primera ejecución o JIT).
  - **Control con el tensor exacto de Python: 5/5.** IoU mínima 0.991–0.998; |Δscore| máx 0.0003–0.0060 (bolígrafo 0.0057, laptop 0.0060, libro 0.0003, moneda 0.0047, mouse 0.0017).
  - **Camino completo de la app** (JPEG → EXIF → redimensión → modelo): **3/5**, igual que antes. Bolígrafo: 0.82 / 0.51 / 0.51 frente a 0.80 / 0.55. Mouse: caja extra de 0.50.
- **Conclusión verificada**: con la misma entrada, el modelo y LiteRT del teléfono dan las mismas detecciones que Python. Las diferencias del camino completo vienen de la entrada, no del modelo ni de la redimensión, que es idéntica a TF (§ anterior).
- **Diferencia de píxeles entre la entrada de la app y la de Python** (media/máx, escala 0–255):
  - boli 3.88 / 64.3;
  - libro 1.87 / 81.5;
  - mouse 1.02 / 8.8;
  - laptop 0.84 / 3.6;
  - moneda 0.93 / 4.5.
- **Causa probable** (correlación verificada, no aislada experimentalmente):
  - Los 3 `.jpeg` (bolígrafo, libro y mouse, de 1536×2048) llevan **perfil de color ICC Display P3**; los `.jpg` de laptop y moneda no llevan perfil (comprobado con Pillow).
  - Android convierte a sRGB al leer los píxeles (`getPixels` devuelve sRGB); TF decodifica ignorando el perfil.
  - El resto (≈ 0.9 de media en las imágenes sin perfil) se atribuye a diferencias del decodificador JPEG.
  - Las dos discrepancias son de detecciones con score cerca del umbral (0.50–0.55), las únicas sensibles a una diferencia de entrada tan pequeña.
- **Relevancia para la app**: en el uso real la entrada son fotogramas de cámara (YUV de ARCore), no JPEG con perfil ICC. Esta diferencia solo afecta a la prueba con archivos. No se corrige; si hiciera falta, se leerían los píxeles crudos con `copyPixelsToBuffer` en lugar de `getPixels`.
- **Etapa 2: objetivo cumplido** (pendiente de la confirmación del usuario):
  - el modelo se ejecuta localmente y es numéricamente fiel;
  - la orientación EXIF es correcta (laptop EXIF 3 y moneda EXIF 6 coinciden también por el camino completo);
  - la redimensión es idéntica a la del entrenamiento;
  - latencia de inferencia ≈ 30–38 ms.
- **El usuario da por cerrada la etapa 2** (2026-11-25).

### 2026-11-25: etapa 3 (detección en vivo), compilada
- **`DeteccionEnVivo.kt`**:
  - En cada `onSessionUpdated`, si el hilo de inferencia está libre: `frame.acquireCameraImage()` (YUV_420_888 de ARCore), se copian los planos y la `Image` se cierra enseguida.
  - Si el hilo está ocupado, el fotograma se descarta y no se acumula latencia.
  - En el hilo de inferencia (uno solo, porque el `Detector` no es seguro entre hilos):
    - YUV → ARGB (BT.601 de rango completo);
    - giro horario hasta la vista del usuario;
    - `redimensionarComoTF` (variante sobre arreglo de píxeles, mismo algoritmo validado en la etapa 2);
    - inferencia;
    - posprocesado al umbral mínimo (0.2). La interfaz filtra con el umbral elegido. Es equivalente porque el NMS por clase solo suprime con cajas de score mayor.
- **Orientación y dibujo**:
  - El giro (0/90/180/270) se deduce de `frame.transformCoordinates2d(IMAGE_NORMALIZED → VIEW)`, no de la orientación del sensor.
  - Las cajas se devuelven a coordenadas de la imagen sin girar y se transforman a píxeles de la vista con la misma función, que incluye el recorte de la pantalla.
  - **Verificado** con una réplica en Python de los índices: el giro es igual a `np.rot90` horario y la transformación inversa es correcta en 48/48 píxeles para cada rotación.
- **Interfaz**:
  - cajas con color por clase, etiqueta "Nombre NN%" (nombres del catálogo) y contador de objetos;
  - control del **umbral** (20–90 %, pasos de 5 %, 50 % por defecto; req. 3.4.5);
  - botón iniciar/pausar el reconocimiento (req. 3.9.1);
  - mensajes "sin detecciones" y "confianza baja";
  - línea de rendimiento: resolución del fotograma de CPU, conversión, inferencia, total desde la captura y FPS de detección (media móvil).
  - El toque sigue colocando el cubo de la etapa 1; la selección de objetos es la etapa 4.
- **Verificado**: `assembleDebug` sin errores ni avisos en el código de la app. **Pendiente**: prueba en el moto g34 5G (cajas alineadas con los objetos, 2 objetos a la vez, FPS y latencias).

### 2026-11-26: etapa 3, prueba en el dispositivo (capturas en `Recursos/`, fuera de git)
- **Funciona** (verificado en las capturas):
  - las cajas caen sobre los objetos (bolígrafo, mouse, moneda), sin desplazamiento, giro ni espejo;
  - **detecta 2 objetos a la vez** (Mouse 93 % + Moneda 81 %; req. 3.4.6);
  - funcionan el umbral y la pausa.
- **Rendimiento medido** (insuficiente):
  - fotograma de CPU de **1920×1080**;
  - conversión 100–328 ms;
  - inferencia 87–233 ms (frente a 30–38 ms en la prueba offline: probable competencia por CPU con ARCore y el renderizado, sin verificar);
  - total desde la captura 193–536 ms;
  - **2.6–4.1 FPS** de detección.
- **Errores del modelo observados** (para el análisis de errores del reporte, 3.10 A):
  - Moneda 57 % sobre el mouse, junto a Mouse 61 %: dos clases sobre el mismo objeto; el NMS es por clase.
  - Bolígrafo 71 % y 65 % en las repisas de un mueble (escena sin objetos de las clases).
  - Según el usuario, en una prueba con el profesor la laptop del profesor se detectó como libro.
- **Optimización 1**: `CuadroYuv.aTensor` construye el tensor directamente desde YUV y convierte solo los píxeles que muestrea la redimensión (≈ 4·256² frente a 1920·1080, ≈ 8 veces menos). **Verificado** con una réplica en Python frente a girar la imagen completa + `tf.image.resize`: diferencia **exactamente 0** en las 4 rotaciones. Compila sin errores. Pendiente de medir en el dispositivo.
- **Resultado tras la optimización 1** (medido por el usuario): **8.3 FPS de media**. El usuario lo considera aceptable y no pide más optimización. **Etapa 3 cerrada.**
- Mejora del modelo (falsos positivos en escenas reales): se trabaja del lado del modelo (Run 8 con mosaico, bitácora del modelo §14.16). La app no cambia: solo se sustituirá el `.tflite` si el nuevo modelo se adopta.
- **Siguientes optimizaciones posibles** (descartadas por ahora):
  - elegir una configuración de cámara de ARCore con un fotograma de CPU menor (p. ej. 640×480);
  - probar menos hilos o el delegado de GPU para la inferencia.

### 2026-11-27: cambio de modelo al Run 8 (mosaico) para probarlo en escenas reales
- Motivo: el Run 8 (E7, mosaico 2×2) da mAP **0.889** en `.tflite` frente a 0.877 del m6 (bitácora del modelo §14.17; `diagnostico/export_m8/verificacion.txt`). Lo que hay que comprobar en el teléfono son los falsos positivos en escenas reales. Autorizado por el usuario.
- Cambios (aprobados):
  - `recursos/config_inferencia.json`: `detector_m8.tflite`, SHA256 `9014665eee4705506ce12840d969f4ea566b9925298f6d7e73674b82768db7ad`, `labels_m8.txt`. El contrato (entrada, salidas por shape, umbrales) no cambia.
  - `build.gradle.kts`: copia `archivo/detector_m8.tflite` y `labels_m8.txt`. La tarea pasa de `Copy` a `Sync` para que un modelo anterior no se quede en el APK (con `Copy`, el APK seguía incluyendo `detector_m6.tflite`).
  - `herramientas/referencia_offline.py` y `PruebaOffline.kt` leen el modelo y las etiquetas de `config_inferencia.json` (antes estaba fijo el m6). La referencia offline se regeneró con el m8.
- **Verificado**: `assembleDebug` BUILD SUCCESSFUL. El APK solo contiene `detector_m8.tflite` (SHA256 dentro del APK = el archivado), `labels_m8.txt`, `config_inferencia.json` y la referencia.
- Volver al m6: restaurar las tres referencias (archivo, sha256 y etiquetas) en `config_inferencia.json` y las dos rutas de `build.gradle.kts`.
- **Pendiente**: prueba en el moto g34 5G con escenas mixtas (laptop/libro, repisas, mouse con moneda) y la prueba offline (5/5 en la pantalla de la etapa 2).

### 2026-11-29: prueba del m8 en escenas reales (5 capturas del usuario en `Recursos/`, fuera de git)
- **Resultado: el m8 no resuelve los falsos positivos en escenas reales.** Errores observados (para el análisis de errores del reporte, 3.10 A):
  - Escritorio sin objetos de las clases (teclado, control, plato con cuchara, estuche de lentes, monitor): bolígrafo sobre el borde del monitor y una caja de **libro de casi todo el encuadre**.
  - Caja de un kit de modelismo: **Libro 95 %**, con una caja de casi todo el encuadre. Objeto rectangular parecido a un libro.
  - Repisas con una caja de cartón: **Laptop 78 %**, con una caja de casi todo el encuadre.
  - **Mouse solo, detectado como Moneda 87 %**, con la caja bien localizada y la clase equivocada (mouse azul claro con LED rosa). Con el m6 había salido Mouse 61 % + Moneda 57 %.
  - Objeto oscuro sobre una hoja de instrucciones: Laptop 94 % con caja de casi todo el encuadre. **Sin confirmar** si hay una laptop en la escena (pregunta pendiente al usuario).
- Patrón: cajas de libro/laptop que ocupan casi todo el encuadre con confianza alta. Hipótesis (no demostrada): en el dataset, laptop y libro suelen llenar la foto, y no hay imágenes de fondo, así que el modelo asocia "superficie grande con textura" a esas clases.
- Las capturas son de escenas distintas a las del m6, así que **no permiten comparar m6 y m8** con rigor.
- Detalle de la interfaz: si la caja empieza arriba, su etiqueta queda tapada por el panel de información (pendiente para la etapa 4).

### 2026-11-29: cambio de modelo al Run 9 (fondos de COCO + mosaico)
- Motivo: el Run 9 corrige casi todos los falsos positivos en escenas sin objetos. Fondos de val con algún FP: 15/132, frente a 113/132 del m8. mAP del `.tflite` 0.849 en la validación con fondos (m8: 0.774). Bitácora del modelo §14.19–14.20. Autorizado por el usuario.
- Cambios: `config_inferencia.json` (`detector_m9.tflite`, SHA256 `d1c5fea296b7dea48d8c91c0dcc6033bc4c96513c30212ac2d186db009ac8d4f`, `labels_m9.txt`) y las dos rutas de `build.gradle.kts`. Referencia offline regenerada.
- **Verificado**: `assembleDebug` BUILD SUCCESSFUL. El APK contiene solo `detector_m9.tflite` (SHA256 = el archivado) y `labels_m9.txt`.
- **Aviso para la prueba offline**: con el umbral 0.5, la referencia del m9 solo detecta en 2 de las 5 imágenes (libro 0.95 y 5 monedas). Bolígrafo, mouse y laptop quedan por debajo (scores máximos 0.46, 0.48 y 0.30). Es lo esperado del modelo nuevo, no un fallo de la app. La pantalla debe coincidir con esa referencia.
- **Propuesta pendiente**: bajar el umbral por defecto a 0.4 (precisión 0.848 / recall 0.686 en val, frente a 0.872 / 0.631 con 0.5). Primero se prueba con el slider.
- **Pendiente**: prueba en el moto g34 5G con las mismas escenas que fallaron con el m8 (escritorio, kit de modelismo, repisas, mouse solo).

### 2026-11-29: prueba del m9 en escenas reales (15 capturas del usuario de las 15:46–16:11, en `Recursos/`, fuera de git)
- **Falsos positivos (comparados con el m8 en escenas parecidas):**
  - Desaparecen las cajas de libro/laptop de todo el encuadre con umbral 0.5: tablero con instrucciones y kit, cama y cobijas (0 detecciones). El mouse solo ya no sale como moneda.
  - En repisas con umbral 0.2 solo quedan bolígrafo 54 % y 40 % sobre una pila de papeles.
  - Persisten con score ≥ 0.5:
    - **bolígrafo 76 % sobre la barra de tareas del monitor** (objeto delgado y horizontal);
    - **mouse 71 %** en una escena de piso y zapato (umbral 0.55), con una caja de casi todo el encuadre.
  - Con umbral 0.2 aparecen libro 33 % de todo el encuadre y bolígrafo 22 % en el monitor.
- **Recall en escenas reales (errores para el reporte, 3.10 A):**
  - Libro cerrado sobre una cobija: no se detecta con 0.5. En otro fotograma sale con una caja de todo el encuadre.
  - Libro abierto: 97 %, con una caja más grande que el libro.
  - Mouse sobre el escritorio: no se detecta con 0.5.
  - Bolígrafos sobre el escritorio o la mesa: 27–48 % con cajas holgadas que abarcan varios bolígrafos. Sobre el tapete con teclado no se detectan ni con 0.2.
  - Monedas sobre el tapete oscuro: 21–80 %, una sin detectar. Sobre la mesa de madera: bolígrafo 58 % y dos monedas con score alto (escena limpia: bien).
- Rendimiento: 2.5–13.3 FPS e inferencia de 47–481 ms según la escena. Las cifras bajas coinciden con escenas al sol (posible calentamiento; sin verificar).
- Lectura:
  - El m9 corrige el error dominante (detectar algo en todas partes).
  - El problema principal pasa a ser el **recall en escenas reales**: los objetos reales suelen quedar entre 0.2 y 0.5.
  - Hipótesis: falta variedad de escenas en los datos de los 5 objetos (entrenado desde cero con ≈ 1,100 fotos).

### 2026-11-29: el m9 queda como modelo definitivo y el umbral por defecto pasa a 0.4
- Decisión del usuario: el modelo no cambia más en esta etapa. Las limitaciones están en la bitácora del modelo §14.21. Se sigue con la app.
- Cambio: `config_inferencia.json`, `umbral_score_defecto` de 0.5 a 0.4. El slider y la detección lo leen de ahí, sin cambios de código. Referencia offline regenerada con 0.4: bolígrafo 0.46 y 0.44, libro 0.95, 5 monedas, mouse 0.48, laptop sin detección (0.30).
- **Verificado**: `assembleDebug` BUILD SUCCESSFUL; el `config_inferencia.json` del APK tiene `umbral_score_defecto: 0.4` y `detector_m9.tflite`.
- `PLAN_DESARROLLO.md` actualizado (modelo m9, umbral 0.4).

### 2026-11-29: etapa 4, selección → raycast → ancla → panel con la ficha (aprobada por el usuario)
- **Selección**: tocar dentro de un recuadro selecciona ese objeto (si hay varios encimados, el más pequeño). Se muestra "Seleccionado: {clase} ({confianza}%)". Tocar fuera de los recuadros muestra la instrucción de seleccionar. El cubo de prueba de la etapa 1 deja de colocarse con un toque libre.
- **Asociación detección → posición (req. 3.1.5)**: `raycastCaja` hace `frame.hitTest` en el centro de la caja y, si no encuentra superficie, en puntos más bajos de la caja (75 % y 92 % de su alto, donde la base del objeto suele tocar la mesa) y a los lados. Acepta un plano (dentro de su polígono), un `DepthPoint` (Depth API) o un punto con normal estimada. Si nada responde: mensaje "sin superficie", y el siguiente toque sobre una superficie coloca el panel de la clase pendiente (req. 3.7).
- **Panel**:
  - Nuevo `Panel.kt`: `leerCatalogo` lee la ficha completa y `dibujarFicha` la dibuja como bitmap de 900 px de ancho (cabecera del color de la clase, descripción, función principal, características con viñetas; textos de `textos_ui.json`).
  - En la escena: `AnchorNode` con una marca de 1.5 cm en el punto anclado y un `BillboardNode` de SceneView de 0.28 m de ancho, 5 cm por encima de la marca. La posición de la cámara de ARCore orienta el panel siempre hacia la cámara.
  - Un solo panel: uno nuevo reemplaza al anterior. "Eliminar panel" lo quita.
- **Medición (para 3.10 B)**: la línea del ancla muestra "Selección → panel: N ms", desde el toque de selección hasta crear el ancla. Si hubo que tocar una superficie, incluye el tiempo de espera del usuario.
- **Interfaz**: las etiquetas de las cajas ya no quedan bajo el recuadro de información. Si no caben encima de la caja, se dibujan dentro, y no se salen por los lados.
- Textos nuevos en `strings.xml`, tomados de los aprobados en `textos_ui.json` (seleccionado, instrucción, sin superficie, panel colocado/reemplazado, títulos de la ficha). Únicos textos nuevos: el título "Detector RA (etapa 4)" y el dato de tiempo.
- **Verificado**: `assembleDebug` BUILD SUCCESSFUL, sin errores ni avisos en el código Kotlin. **Pendiente**: prueba en el moto g34 5G (el panel permanece en su sitio al cambiar de punto de vista, se lee y mira a la cámara, reemplazo y eliminación, caso sin superficie).

### 2026-11-29: etapa 4, prueba en el dispositivo y panel 30 % más pequeño
- **Prueba del usuario** (4 capturas, 17:29–17:30, en `Recursos/`):
  - selección de un bolígrafo (53 %) → panel colocado al instante ("Selección → panel: 3 ms", raycast sobre el plano de la mesa);
  - el panel queda anclado y orientado hacia la cámara, y se lee bien;
  - la etiqueta de la caja ya no queda tapada.
- **Problema**: el panel era demasiado grande para objetos pequeños. Con el bolígrafo había que alejarse mucho para verlo completo, y al alejarse se pierde la caja (el panel sigue en su ancla, como se espera).
- **Cambio** (pedido por el usuario): panel reducido un 30 %, con el ancho de 0.28 a 0.196 m y la elevación de 0.05 a 0.035 m. La resolución del bitmap no cambia (900 px), así que la nitidez no empeora.
- **Verificado**: `assembleDebug` BUILD SUCCESSFUL. Pendiente: confirmación en el dispositivo.
- Observado de paso, para el análisis de errores: Libro 81 % con una caja de todo el encuadre sobre una cobija con herramientas (FP residual del m9).

### 2026-11-29: etapa 4 cerrada y etapa 5 (robustez y evidencias)
- **Etapa 4 cerrada** por el usuario. Panel de 0.196 m confirmado en el dispositivo (capturas de las 17:38–17:40). Se reemplaza el panel ("Panel reemplazado por el de Bolígrafo", 58 ms) y se elimina; el caso sin superficie lo probó el usuario en vivo, sin capturas.
- Observación: con el recuadro de información grande, el panel 3D queda en parte detrás de él.
- **Etapa 5, cambios**:
  1. **Pérdida y recuperación del seguimiento (req. 3.6)**:
     - si la cámara deja de rastrear después de haber rastreado, se muestra "Se perdió el seguimiento… el panel se mostrará de nuevo al recuperarlo" (o "Mueve el teléfono…" si no hay panel);
     - al recuperarlo se muestra "Seguimiento recuperado" durante 3 s.
     - Corrección: `onTrackingFailureChanged` con `NONE` dejaba fijo "Seguimiento recuperado"; ahora `NONE` equivale a sin fallo.
  2. **Ancla perdida definitivamente**: si el ancla pasa a `STOPPED`, se quita el panel y se avisa (texto nuevo `panel_perdido`).
  3. **Objeto seleccionado perdido**: si la clase seleccionada no aparece en las detecciones durante 2 s, se muestra "El objeto seleccionado ya no se detecta…". El panel sigue anclado.
  4. **Errores de carga**: si el modelo o el catálogo no cargan, se muestra una pantalla con el mensaje aprobado y el detalle técnico, en lugar de cerrar la app.
  5. **Botón "Capturar evidencia"** (decisión de diseño del 25-nov), en el nuevo `Evidencia.kt`:
     - guarda como PNG el último fotograma analizado, orientado como lo vio el modelo (1080×1920);
     - dibuja cajas sólidas para las detecciones sobre el umbral y discontinuas grises para las que van del umbral mínimo (0.2) al umbral;
     - añade una franja con fecha, SHA del modelo, umbral, latencias, FPS, detecciones sobre y bajo el umbral, panel, estado del ancla y tiempo selección → panel;
     - destino: `Imágenes/DetectorRA/evidencia_AAAAMMDD_HHMMSS.png` (MediaStore, sin permisos en Android 10+);
     - no incluye el panel 3D ni la interfaz. Para eso siguen sirviendo las capturas de pantalla del sistema.
- Otros: colores por clase centralizados en `colorClase`; se quitó `nombresCatalogo` (los nombres salen del catálogo ya cargado); `ResultadoVivo` conserva su fotograma.
- Permiso de cámara e instalación de ARCore: los gestiona SceneView/ARCore (funcionaba desde la etapa 1). Sin cambios.
- **Verificado**: `assembleDebug` BUILD SUCCESSFUL, sin errores ni avisos en el código Kotlin. **Pendiente**: prueba en el dispositivo.

### 2026-11-29: prueba de la etapa 5, botón de datos técnicos y retirada de la prueba offline
- **Prueba de la etapa 5** (6 capturas y una evidencia, 17:53–17:55, en `Recursos/`):
  - **Evidencia** (`evidencia_20261129_175336.png`, 1080×1920 más la franja): fotograma orientado con las cajas bajo el umbral (Bolígrafo 25 % y Libro 25 %, discontinuas, sobre la cobija y sobre las pinzas) y la franja de datos correcta (modelo d1c5fea2, umbral 40 %, latencias, 7.6 FPS, panel de moneda, ancla TRACKING, selección → panel 14 ms). Error para el análisis: en ese fotograma no se detectan con ≥ 0.4 ni el libro ni las dos monedas que hay sobre la mesa.
  - Mensajes: "Seguimiento recuperado", "El objeto seleccionado ya no se detecta…", "Evidencia guardada: Imágenes/DetectorRA/…".
  - Paneles de moneda y bolígrafo colocados (0–14 ms) y estables al moverse.
  - En una captura con la cámara casi cenital solo se ve la marca del ancla sobre la moneda, no el panel. Probablemente queda fuera del encuadre (está por encima del objeto); no se verificó.
- **Cambios pedidos por el usuario**:
  1. **Botón "Ocultar/Mostrar datos técnicos"**: oculta la línea de resolución, latencias y FPS y la del ancla (estado y selección → panel). Visible por defecto. Textos nuevos `boton_mostrar_tecnico` y `boton_ocultar_tecnico`.
  2. **Retirada de la prueba offline (etapa 2)**, que ya cumplió su función:
     - se eliminaron `PruebaOffline.kt`, `Imagenes.kt` (solo la usaba la prueba), `app/herramientas/referencia_offline.py` y `src/debug/assets/pruebas/`, que tenía copias de 5 imágenes del dataset y ya no entran en el APK;
     - se eliminaron también las funciones de `Detector` solo para la prueba (`preprocesar`, `entradaActual`, `detectar`), la dependencia `androidx.exifinterface` y el texto del botón;
     - la verificación de la etapa 2 queda registrada arriba en esta bitácora y el código está en el commit `5e5579a`.
- **Verificado**: `clean assembleDebug` BUILD SUCCESSFUL, sin errores ni avisos en el código Kotlin. El APK solo contiene el modelo, las etiquetas, el catálogo, la configuración y los recursos de SceneView: ninguna imagen del dataset. Tamaño: 72.4 MB (antes 84.6 MB).

### 2026-11-29: etapa 5 cerrada; etapa 6 (evaluación de la RA, 3.10 B) preparada
- **Etapa 5 cerrada** por el usuario: el botón de datos técnicos funciona y la app arranca bien sin la prueba offline.
- **Medición de latencia para 3.10 B.6**:
  - `AnalizadorEnVivo` guarda las últimas 100 inferencias (`MAX_HISTORIAL`, ≈ 12–15 s) y calcula media, mediana y p95 de la conversión, la inferencia y el total, más los FPS medios (`resumenLatencias`);
  - la franja de la evidencia añade una línea con esas estadísticas.
  - Verificado: `assembleDebug` BUILD SUCCESSFUL, sin errores ni avisos en el código Kotlin.
- **Protocolo de pruebas**: `app/PRUEBAS_RA.md`.
  - 12 pruebas: 5 favorables y 7 difíciles. Cubren los 7 puntos de 3.10 B: anclaje, permanencia, recuperación, selección/eliminación, 2 objetos, latencia, selección → panel.
  - Evidencias en `Recursos/pruebas_etapa6/Pxx/`, con tabla de resultados a completar.
  - La laptop no se prueba: el equipo no tiene una.
- **Pendiente**: ejecución por el usuario.

### 2026-11-29: etapa 6, primera ronda de pruebas (P01–P07, P10, P12)
- Evidencias en `Recursos/pruebas_etapa6/` (21:24–21:38): 15 capturas, una evidencia (P05) y notas en P06, P07 y P10. Tabla y resumen provisional en `app/PRUEBAS_RA.md`.
- **Cumplen**: P01, P02, P03, P04, P06 y P12.
- **Cumplen en parte**: P05 (4.4 FPS frente a ≈ 8 esperados), P07 (no hay registro del mensaje de movimiento rápido) y P10 (el panel se mantuvo solo en 1 de 3 intentos a distancia).
- **Pendientes, sin evidencias**: P08 (poca luz), P09 (superficie lisa) y P11 (distractores).
- **Mediciones**:
  - inferencia 155 / 169 / 236 ms (media / mediana / p95 de 100), total 210 / 216 / 319 ms;
  - selección → panel ≤ 10 ms en las 6 colocaciones;
  - la latencia instantánea varió entre 36 y 565 ms. **Hipótesis, no verificada**: ahorro de batería o limitación térmica (la batería aparece en rojo en las capturas).
- **Errores observados**: Libro 59 % con una caja que ocupa todo el encuadre (P12, falso positivo conocido); en P10, el panel se desplazó muy lejos en un intento.
- Observación de protocolo: P03 y P04 tienen la misma captura, y P06 y P10 comparten una. Según el usuario, ningún objeto ni escena es del dataset: el libro, el bolígrafo y las monedas son otros ejemplares (las monedas, de las mismas denominaciones que se usaron en el entrenamiento), y el tablero no aparece en el dataset.

### 2026-11-29: etapa 6, segunda ronda (P08, P09, P11)
- Evidencias de 22:30–22:41: 8 capturas, sin notas. P05 no se repitió.
- **P08 (poca luz), parcial**:
  - la detección es intermitente: hay fotogramas con 0 objetos, otros con Moneda 75 % y Bolígrafo 53 %, y otros con solo Moneda 49 %;
  - no apareció el aviso de poca luz y no se intentó anclar.
- **P09 (vidrio brillante), parcial**:
  - Moneda 71 %, que baja del umbral cuando hay reflejo;
  - ARCore sí encontró superficie en el vidrio, así que no se mostró el mensaje "sin superficie";
  - no hay captura de un panel colocado.
- **P11 (distractores), parcial**:
  - Moneda 91 % y 97 %;
  - un falso positivo de Moneda 46 % sobre una mancha blanca;
  - el bolígrafo rojo y negro no se detecta;
  - el teclado y la memoria USB no generan falsos positivos.
- **FPS**: en esta ronda la batería ya no aparece en rojo y hay lecturas de 8.1–9.2 FPS. Esto es coherente con la hipótesis del ahorro de batería, pero no la demuestra, porque P05 no se repitió.
- **Etapa 6 completa**: 6 pruebas cumplen y 6 cumplen en parte. Tabla y resumen en `app/PRUEBAS_RA.md`.

### 2026-11-29: etapa 7 (entrega)
- **App**:
  - el título de la pantalla pasa de "Detector RA (etapa 5)" a "Detector RA" (`app_nombre`);
  - se eliminaron 6 textos de etapas anteriores que ya no se usaban (`etapa1_*`, `panel_prueba_*`, `etapa3_titulo`, `etapa4_titulo`; `etapa5_titulo` se sustituyó);
  - versión: `versionName` 1.0, `versionCode` 2.
- **Documentos**:
  - `app/README.md` (nuevo): requisitos de hardware, instalación del APK, compilación, uso, arquitectura y limitaciones;
  - `app/recursos/LICENCIAS_Y_ATRIBUCIONES.md`, versión final:
    - modelo m9;
    - atribución de COCO 2017 con el reparto de licencias de las 595 imágenes de fondo (de `fondo_mapeo.csv`);
    - versiones fijadas de las bibliotecas;
    - se corrigió la mención a una pantalla "Acerca de", que no existe.
- **APK**:
  - `clean assembleDebug` BUILD SUCCESSFUL;
  - copia en `Recursos/entrega/DetectorRA-1.0.apk` (fuera de git), 69 MB, SHA256 `05f702a2243b4347b92fa8dd6ba9631593198a8f987330e5b4f84575f3121fef`;
  - *assets*: solo `detector_m9.tflite`, `labels_m9.txt`, `catalogo.json` y `config_inferencia.json`.
- **Pendiente**: que el usuario instale y pruebe este APK, y el commit cuando lo indique.
