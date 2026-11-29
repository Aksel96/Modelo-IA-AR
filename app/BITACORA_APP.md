# Bitácora de desarrollo de la aplicación (RA)

Registro del desarrollo de la aplicación móvil que usa el detector. Es independiente de `BITACORA_REENTRENAMIENTO.md`, que documenta solo el modelo; aquí no se registran entrenamientos ni experimentos del modelo.

**Responsable del desarrollo:** Claude, con revisión y aprobación del usuario antes de aplicar cada cambio.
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
