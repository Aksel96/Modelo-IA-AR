# Detector RA: aplicación Android de realidad aumentada

La app reconoce en vivo 5 tipos de objeto (bolígrafo, laptop, libro, moneda y mouse) con el detector propio del proyecto (SSD-MobileNetV2 entrenado desde cero). Al tocar un objeto detectado, coloca junto a él un panel 3D con su ficha, anclado al espacio con ARCore. La inferencia es **local**: la app no necesita conexión a internet.

- **Modelo**: `detector_m9.tflite` (Run 9; mAP@0.5 = 0.849 en validación) con `labels_m9.txt`. Umbral de confianza por defecto: 40 %.
- **Tecnología**: Kotlin, Jetpack Compose, ARCore + SceneView 4.74.0 (panel 3D) y LiteRT 2.4.0 (inferencia en CPU).
- **Documentación**:
  - desarrollo: [`BITACORA_APP.md`](BITACORA_APP.md);
  - plan: [`PLAN_DESARROLLO.md`](PLAN_DESARROLLO.md);
  - pruebas de RA: [`PRUEBAS_RA.md`](PRUEBAS_RA.md);
  - licencias: [`recursos/LICENCIAS_Y_ATRIBUCIONES.md`](recursos/LICENCIAS_Y_ATRIBUCIONES.md).

## Requisitos de hardware

| Requisito | Detalle |
|---|---|
| Teléfono Android compatible con ARCore | Lista oficial: <https://developers.google.com/ar/devices>. Sin ARCore la app no se instala desde una tienda ni puede iniciar la sesión de RA. |
| Android 7.0 (API 24) o superior | `minSdk = 24`; `targetSdk = 36`. |
| OpenGL ES 3.0 | Lo exige el manifiesto. |
| Cámara trasera | Se pide el permiso al abrir la app. |
| Google Play Services para RA | Se instala o actualiza desde Play Store. La app lo pide si falta. |
| Espacio libre | ≈ 75 MB para la app, más las evidencias (PNG de 2–3 MB cada una). |

**Dispositivo de pruebas**: Motorola moto g34 5G (compatible con ARCore y con la Depth API). En ese teléfono la inferencia tardó de media 155 ms (p95 236 ms; 4.4 FPS) y las lecturas instantáneas llegaron a 8–9 FPS. Detalle en [`PRUEBAS_RA.md`](PRUEBAS_RA.md).

## Instalación del APK

El APK de la entrega es `DetectorRA-1.0.apk` (versión 1.0, 69 MB; SHA256 `05f702a2243b4347b92fa8dd6ba9631593198a8f987330e5b4f84575f3121fef`). No está en el repositorio: se entrega aparte, como el dataset. Es una copia de `app/android/app/build/outputs/apk/debug/app-debug.apk`, firmada con la clave de depuración. Una compilación nueva puede dar un SHA256 distinto.

1. Copiar el APK al teléfono, abrirlo y permitir "instalar apps de origen desconocido" cuando Android lo pida.
2. Alternativa con un PC: activar la depuración USB y ejecutar `adb install -r DetectorRA-1.0.apk`.
3. Abrir **Detector RA**, aceptar el permiso de cámara e instalar Google Play Services para RA si lo pide.

## Compilación desde el código

Requisitos:
- **JDK 21**;
- **Android SDK** con la plataforma **API 37** y Build-Tools recientes (por ejemplo, instalados con Android Studio);
- el SDK indicado en `app/android/local.properties` (`sdk.dir=…`), que Android Studio crea solo.

Gradle 9.9.2 se descarga con el *wrapper*. Las dependencias están fijadas en `app/android/gradle/libs.versions.toml`.

```powershell
cd app\android
$env:JAVA_HOME = 'C:\Ruta\al\jdk-21'
.\gradlew.bat assembleDebug
```

En Linux/macOS: `./gradlew assembleDebug`. También se puede abrir `app/android/` en Android Studio y ejecutar la app con ▶ en un teléfono conectado.

**Recursos que se copian al compilar.** La tarea `copiarRecursosApp` (en `app/android/app/build.gradle.kts`) sincroniza los recursos en los *assets* desde su ubicación única en el repositorio:
- `archivo/detector_m9.tflite` y `archivo/labels_m9.txt`;
- `app/recursos/catalogo.json` y `app/recursos/config_inferencia.json`.

Por eso hay que compilar dentro del repositorio completo, no solo con la carpeta `app/`.

Para cambiar de modelo hay que actualizar dos sitios:
- esa tarea;
- el bloque `modelo` de `config_inferencia.json` (archivo, SHA256 y etiquetas).

## Uso

1. **Reconocer el entorno**: mover el teléfono despacio sobre una mesa con textura hasta que aparezcan los puntos y planos de ARCore.
2. **Detectar**: los objetos reconocidos aparecen en recuadros de color con su clase y confianza. El control deslizante cambia el umbral (20–90 %). "Pausar reconocimiento" detiene la inferencia.
3. **Seleccionar y anclar**: al tocar un recuadro, el panel con la ficha del objeto (nombre, descripción, función principal y características) se coloca sobre el objeto, siempre orientado hacia la cámara. Si no se encuentra una superficie cerca del objeto, la app pide tocar una superficie cercana.
4. **Reemplazar o eliminar**: solo hay un panel a la vez. Seleccionar otro objeto lo reemplaza y "Eliminar panel" lo quita.
5. **Mensajes**: la app avisa cuando:
   - se pierde o se recupera el seguimiento;
   - hay poca luz o movimiento rápido;
   - no hay detecciones o hay confianza baja;
   - el objeto seleccionado deja de detectarse;
   - se pierde el ancla.
6. **Evidencias**: "Capturar evidencia" guarda en `Imágenes/DetectorRA/` un PNG con el fotograma analizado, las cajas (también las que quedan bajo el umbral) y una franja con modelo, umbral, latencias (media / mediana / p95 de las últimas 100 inferencias), FPS y estado del panel.
7. **Datos técnicos**: "Ocultar/Mostrar datos técnicos" oculta o muestra la resolución, las latencias, los FPS, el estado del ancla y el tiempo de selección → panel.

## Arquitectura (código en `app/android/app/src/main/java/com/detectorra/app/`)

| Archivo | Función |
|---|---|
| `MainActivity.kt` | Escena de RA (`ARSceneView`), interfaz, selección por toque, raycast (`hitTest`) y gestión del ancla y del panel (`AnchorNode` + `BillboardNode`). |
| `DeteccionEnVivo.kt` | Toma el fotograma YUV de ARCore, lo **orienta** (el modelo exige imagen orientada) y lo convierte a un tensor de 256×256 en [0,1]. También lleva la inferencia en un hilo aparte y el historial de latencias. |
| `Detector.kt` | Carga el `.tflite` con LiteRT (CPU, 4 hilos), identifica las salidas por su forma, decodifica las cajas y aplica NMS por clase (IoU 0.45). |
| `Panel.kt` | Lee el catálogo y dibuja la ficha que se muestra como panel 3D. |
| `Evidencia.kt` | Genera y guarda el PNG de evidencia. |

## Limitaciones conocidas

- El panel queda anclado al **espacio**, no al objeto: si el objeto se mueve, el panel se queda donde estaba.
- Con objetos pequeños vistos de lejos (monedas a más de 1 m), el ancla puede perderse o desplazarse.
- El modelo tiene recall bajo en escenas muy distintas del dataset, cajas holgadas en bolígrafo y libro, y falsos positivos ocasionales: libro en todo el encuadre, moneda sobre manchas claras. Ver `BITACORA_REENTRENAMIENTO.md` §14.21.
- La clase **laptop** no se probó en la app porque el equipo no tenía una.
