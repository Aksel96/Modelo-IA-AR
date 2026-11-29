# Plan de desarrollo de la aplicación (resumen, versión para aprobación)

> Basado en `RecursosMD/Contexto de proyecto.md`. Hasta que lo apruebes no se escribe código; cada etapa se presenta y se aprueba antes de la siguiente. Registro en `app/BITACORA_APP.md`.

## Objetivo (del contexto)
App móvil de **RA espacial** que, con inferencia **local** del detector propio:
- detecta al menos 2 objetos a la vez de las 5 categorías;
- permite **seleccionar** uno;
- muestra su ficha (nombre, descripción, función y características);
- coloca un **panel anclado al entorno** (ARCore), estable al moverse, que se puede eliminar o reemplazar;
- gestiona la pérdida o recuperación del seguimiento.

No vale dibujar etiquetas fijas en la pantalla: el panel debe depender del seguimiento espacial.

## Tecnología propuesta (a confirmar)
| Componente (req. 3.1) | Propuesta |
|---|---|
| Plataforma | **Android nativo, Kotlin** (Android Studio). ARCore es el seguimiento espacial estándar en Android y el `.tflite` corre de forma nativa. |
| 1. Captura | Fotogramas de la cámara de la sesión ARCore (imagen de CPU YUV → RGB), **rotados según la orientación de la pantalla** (el modelo exige imagen orientada). |
| 2. Modelo | `detector_m9.tflite` + `labels_m9.txt` (definitivo desde el 29-nov-2026; antes m6 y m8). Se define en `recursos/config_inferencia.json`. |
| 3. Inferencia local | LiteRT/TFLite en un hilo aparte: 256×256 sin conservar proporción, [0,1], salidas por shape, NMS por clase (IoU 0.45). |
| 4. Seguimiento espacial | ARCore: seguimiento de movimiento + detección de planos. |
| 5. Asociación detección → posición | Raycast (`hitTest`) desde el centro de la caja seleccionada. Si no hay plano, profundidad o *instant placement*; como último recurso, el usuario toca una superficie cercana (permitido por 3.7). |
| 6. Gestor de anclajes | Crear, eliminar y reemplazar el ancla; vigilar el estado de seguimiento (perdido o recuperado) y avisar. |
| 7. Catálogo | `app/recursos/catalogo.json` (hecho, pendiente de tu revisión). |
| 8. Interfaz | Vista de cámara con cajas y confianza, **umbral configurable** (control deslizante, 0.4 por defecto con el m9), toque para seleccionar, botones de colocar, eliminar y reemplazar, mensajes de estado y error. |
| Render del panel | SceneView (ARCore + Filament), que permite mostrar una vista Android como panel 3D. Alternativa: ARCore + OpenGL con el panel como textura. |

## Decisiones de diseño (cuestionario del 25-nov-2026)
- **Un solo panel anclado**: colocar otro reemplaza al anterior; hay un botón para eliminarlo.
- **Panel con la ficha completa del catálogo** (nombre, descripción, función principal y características), siempre orientado hacia la cámara.
- **Evidencia para el reporte**: la app incluye un botón de captura que guarda la imagen con las detecciones, la clase, la confianza y las latencias. Con esas capturas se hacen los ejemplos de aciertos y errores y el análisis de al menos 5 errores (3.10 A, ajustado).

## Entregables a mi cargo, además de la app
- Diagrama de arquitectura (3.1).
- README con instalación, compilación, ejecución, requisitos de hardware, licencias y atribuciones (5.1).
- Reporte técnico en **LaTeX**: entrego los bloques `.tex` que me vayas pidiendo; la portada la diseñas tú.

## Etapas
| # | Etapa | Verificación |
|---|---|---|
| 0 | **Recursos**: catálogo, textos de la interfaz y mensajes de error, licencias y atribuciones | Lo revisas y apruebas tú |
| 1 | **Viabilidad (req. 12)**: proyecto Android + ARCore, planos y ancla con un panel genérico | Funciona en el dispositivo |
| 2 | Inferencia offline en el dispositivo sobre imágenes de val | Mismas detecciones que la referencia de Python (con tolerancia) |
| 3 | Detección en vivo: orientación, preprocesado, NMS, cajas y umbral | 2 objetos a la vez; latencia de inferencia medida |
| 4 | Selección → raycast → ancla → panel con la ficha del catálogo | El panel permanece al cambiar de punto de vista |
| 5 | Robustez: eliminar/reemplazar, pérdida y recuperación, sin detección, confianza baja, sin superficie | Mensajes y comportamiento correctos |
| 6 | Evaluación de la RA (3.10 B): ≥ 10 pruebas documentadas (favorables y difíciles), latencia, tiempo de selección → panel | Tabla de pruebas en la bitácora |
| 7 | Entrega: README (instalación, compilación, ejecución, hardware), licencias, APK | Lista de entregables 5.1 completa |

## Dispositivo
**Motorola moto g34 5G.** Está en la lista oficial de dispositivos compatibles con ARCore ([developers.google.com/ar/devices](https://developers.google.com/ar/devices)) con la nota "Supports Depth API", así que la profundidad se puede usar para colocar el ancla.

## Pendiente
Tu aprobación de la tecnología (Android nativo, Kotlin + ARCore + SceneView + LiteRT) y la revisión de los recursos de la etapa 0.

## Riesgos
- **Orientación**: si el fotograma llega sin rotar, el mAP cae de 0.877 a 0.671 (moneda 0.152).
- **Bolígrafo es la clase débil** (AP 0.55).
- **Rendimiento**: la inferencia en CPU podría limitar los FPS; se puede usar el delegado de GPU y no inferir en todos los fotogramas.

## Ajustes del equipo (ver `RecursosMD/Contexto de proyecto.md`)
- El modelo se entrena desde cero (fe de erratas del enunciado).
- No hay conjunto de prueba independiente.
- El dataset va como `.zip` y nunca en git.

## Reglas
- Cambios pequeños y verificables, registrados en `app/BITACORA_APP.md`.
- No se tocan el modelo ni `BITACORA_REENTRENAMIENTO.md`.
- No se suben el dataset ni `RecursosMD/`.
