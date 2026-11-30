# Etapa 6: pruebas funcionales del sistema de RA (req. 3.10 B)

Protocolo de 12 pruebas: 5 en condiciones favorables y 7 difíciles. Cubren los 7 puntos que exige 3.10 B. Las ejecuta el equipo en el moto g34 5G con el APK actual (modelo m9, umbral por defecto 40 %). El asistente de IA completa la tabla de resultados a partir de las evidencias.

## Condiciones generales

- **Objetos y escenas no usados en el entrenamiento** (3.10 B). Usar lugares distintos de donde se tomaron las fotos del dataset y, si es posible, **otros ejemplares** de los objetos (otro bolígrafo, otro libro, otras monedas). Anotar en "Observaciones" si se usó un objeto que aparece en el dataset.
- Sin laptop disponible: la clase laptop no se prueba en la app (se indica en el reporte).
- Datos técnicos **visibles** durante las pruebas (botón "Mostrar datos técnicos").
- Seguridad (precaución 8): no caminar mirando la pantalla por escaleras ni zonas con obstáculos.

## Evidencias que hay que guardar

- **Captura de pantalla del sistema**: muestra el panel 3D, los recuadros y los mensajes.
- **"Capturar evidencia"** (botón de la app): guarda en `Imágenes/DetectorRA/` el fotograma con las detecciones (también las que quedan bajo el umbral) y una franja con las latencias de las **últimas 100 inferencias** (media, mediana y p95), los FPS, el panel y el tiempo selección → panel.
- Copiar todo a `Recursos/pruebas_etapa6/Pxx/`, una carpeta por prueba (por ejemplo `Recursos/pruebas_etapa6/P03/`). Si hace falta, añadir un `notas.txt` con lo que no se ve en las imágenes ("el panel volvió solo al destapar la cámara", "tardó ~2 s en aparecer").

## Pruebas

| ID | Tipo | 3.10 B | Escenario y pasos | Resultado esperado | Evidencias |
|---|---|---|---|---|---|
| **P01** | Favorable | 1, 7 | Libro sobre una mesa con textura y buena luz. Esperar a que aparezcan los planos, tocar el recuadro del libro. | Panel del libro sobre el objeto; "Selección → panel" en milisegundos. | Captura con el panel. Evidencia. |
| **P02** | Favorable | 2 | Con el panel de P01 colocado: rodear el objeto unos 90° y alejarse y acercarse ~1 m. | El panel sigue sobre el libro (deriva pequeña) y siempre mira a la cámara. | 3 capturas desde puntos de vista distintos. |
| **P03** | Favorable | 5 | Moneda y bolígrafo juntos sobre una mesa, a ~30–40 cm. | Dos recuadros de clases distintas a la vez, con confianza ≥ 40 %. | Captura. Evidencia. |
| **P04** | Favorable | 4 | Colocar el panel de un objeto, seleccionar otro objeto y luego pulsar "Eliminar panel". | "Panel reemplazado por el de …" y luego "Panel eliminado". | Captura después del reemplazo y otra después de eliminar. |
| **P05** | Favorable | 6 | Apuntar fijo a 2 objetos durante ~30 s sin mover el teléfono y pulsar "Capturar evidencia". | Latencias estables; FPS medios del mismo orden que en la etapa 3 (≈ 8). | Evidencia (franja con las estadísticas de 100 inferencias). |
| **P06** | Difícil | 3 | Con un panel colocado, tapar la cámara 3–5 s y destaparla. | "Se perdió el seguimiento…" y, al destapar, "Seguimiento recuperado"; el panel vuelve a su sitio. | Captura tapada (si se alcanza), captura tras recuperar y `notas.txt`. |
| **P07** | Difícil | 3 | Con un panel colocado, mover el teléfono muy rápido unos segundos y luego detenerlo. | "Te estás moviendo muy rápido…" y recuperación; anotar si el panel se desplazó. | Captura durante y después. `notas.txt`. |
| **P08** | Difícil | 1, 5 | Poca luz (luz tenue o una lámpara lejana) con 2 objetos. | Puede bajar la confianza o aparecer "Hay muy poca luz…"; registrar qué se detecta y si se puede anclar. | Captura. Evidencia. |
| **P09** | Difícil | 1 | Objeto sobre una superficie lisa, sin textura o brillante (mesa blanca, vidrio). Seleccionarlo. | Si no hay superficie: "No se encontró una superficie cerca del objeto…", y al tocar una superficie cercana se coloca el panel. | Capturas del mensaje y del panel colocado. `notas.txt`. |
| **P10** | Difícil | 2, 5 | Moneda pequeña: anclar su panel de cerca y alejarse a ~1–1.5 m. | La detección se pierde de lejos ("El objeto seleccionado ya no se detecta…"), pero el panel permanece anclado. | Captura de cerca y captura de lejos. |
| **P11** | Difícil | 5 | Escritorio con distractores (teclado, monitor, control, cables) y 2 objetos de las clases. | Registrar las detecciones correctas y los falsos positivos (también sirven para 3.10 A). | Captura. Evidencia. |
| **P12** | Difícil | 2 | Anclar el panel de un objeto y luego **mover el objeto** 30 cm. | El panel se queda en el lugar original: está anclado al espacio, no sigue al objeto (limitación esperada). | Captura antes y después de mover el objeto. |

## Resultados

*(Los completa el asistente de IA con las evidencias. Cumple = sí / parcial / no.)*

| ID | Fecha y hora | Objetos y escena | ¿Objeto del dataset? | Inferencia media / p95 (ms) | FPS | Selección → panel (ms) | Cumple | Observaciones |
|---|---|---|---|---|---|---|---|---|
| P01 | 29-nov 21:24 | Libro abierto sobre tablero de madera; monedas y bolígrafo cerca | No (otros ejemplares) | 36 (instantánea) | 10.1 | 10 | Sí | Libro 90 % de cerca; panel del libro colocado sobre el objeto; ancla TRACKING. |
| P02 | 29-nov 21:24–21:25 | Mismo panel de P01 desde dos puntos de vista (lejos y cerca, en ángulo) | No (otros ejemplares) | 63 / 80 (instantáneas) | 8.1 / 7.3 | 10 | Sí | El panel sigue sobre el libro y mira a la cámara en ambas capturas. Desde esas posiciones el libro ya no se detecta (0 objetos): el panel no depende de la detección. Solo 2 de las 3 capturas previstas. |
| P03 | 29-nov 21:26 | Bolígrafo y moneda sobre el tablero | No (otros ejemplares) | 279 (instantánea) | 4.3 | — | Sí | Dos clases a la vez: Bolígrafo 78 % y Moneda 47 % (≥ 40 %). La evidencia de P05 repite la escena con Moneda 87 % y Bolígrafo 64 %. |
| P04 | 29-nov 21:26–21:27 | Paneles de libro y moneda | No (otros ejemplares) | 279 (instantánea) | 4.3 | 3 (reemplazo) | Sí | "Panel eliminado" en la captura de P03/P04 (misma imagen en ambas carpetas). "Panel reemplazado por el de Moneda (peso mexicano)" aparece en la captura de P07 (21:27). |
| P05 | 29-nov 21:28 | Bolígrafo y moneda fijos sobre el tablero | No (otros ejemplares) | **155 / 236** (media / p95 de 100; mediana 169) | **4.4** | — | Parcial | Latencia estable (total 210 / 216 / 319 ms; conversión 52 / 43 / 107 ms) y ambas detecciones correctas, sin nada bajo el umbral. Los FPS (4.4) son la mitad de los ≈ 8 esperados; ver resumen. |
| P06 | 29-nov 21:29 | Panel de moneda; cámara tapada | No (otros ejemplares) | 115 (instantánea) | 7.7 | 10 | Sí | Tras destapar: "Seguimiento recuperado", ancla TRACKING y panel en su sitio. Según `notas.txt`, el primer mensaje no se pudo capturar, pero se recuperó bien. Hay una caja "Bolígrafo 50 %" en la parte superior, tapada por el recuadro de información; no se puede saber si es un falso positivo. |
| P07 | 29-nov 21:27 | Panel de moneda; movimiento rápido | No (otros ejemplares) | — (la notificación de Instagram tapa la línea técnica) | — | 3 | Parcial | Según `notas.txt`, el panel casi no se desplazó del objeto, y en la captura sigue sobre la moneda. No hay registro del mensaje "Te estás moviendo muy rápido…". |
| P08 | 29-nov 22:30–22:32 | Bolígrafo y dos monedas sobre el tablero, con luz tenue | No (otros ejemplares) | 118 / 58 / 167 (instantáneas; una tapada por una notificación) | 6.8 / 8.1 / 5.3 | — | Parcial | La detección es intermitente: 0 objetos en las dos primeras capturas (en una, "Hay objetos con confianza menor al umbral…"); luego Moneda 75 % y Bolígrafo 53 %; luego solo Moneda 49 %, sin detectar el bolígrafo ni la moneda pequeña y oscura. No apareció "Hay muy poca luz…" (ARCore siguió con seguimiento normal) y no se intentó anclar (Ancla: –). |
| P09 | 29-nov 22:36 | Moneda sobre vidrio oscuro y brillante, con reflejo de linterna | No (otros ejemplares) | 384 / 54 (instantáneas) | 3.2 / 6.3 | — | Parcial | Moneda 71 % sobre el vidrio. ARCore sí encontró superficie en el vidrio (puntos y anillo de plano visibles), así que no aplicó el mensaje "No se encontró una superficie…". No hay captura de un panel colocado (Ancla: –). En la segunda captura la moneda quedó bajo el umbral por el reflejo. |
| P10 | 29-nov 21:29–21:37 | Moneda sobre el tablero, anclada de cerca y vista a ~1–1.5 m | No (otros ejemplares) | 210 / 102 / 164 (instantáneas) | 3.6 / 5.8 / 5.0 | 10 / 0 / 7 (un valor por intento) | Parcial | De lejos, la moneda queda bajo el umbral y aparecen "Hay objetos con confianza menor…" y "El objeto seleccionado ya no se detecta…" (esperado). Tres intentos (`notas.txt`): (1) el panel desapareció al moverse (la captura de 21:29 muestra el ancla en PAUSED); (2) el panel se desplazó a la izquierda y muy lejos, más allá de la profundidad del cuarto; (3) el panel se quedó cerca de la moneda y volvió casi a su lugar al acercarse (captura de 21:37). La permanencia a distancia no es fiable: 1 de 3. |
| P11 | 29-nov 22:41 | Superficie oscura con teclado iluminado, memoria USB, objeto negro con manchas blancas y botones, bolígrafo rojo y negro, y moneda | No (otros ejemplares) | 72 / 70 (instantáneas) | 8.3 / 9.2 | — | Parcial | Correctas: Moneda 91 % y 97 %. Falso positivo: Moneda 46 % sobre una mancha blanca irregular. Falso negativo: el bolígrafo rojo y negro no se detecta en ninguna de las dos capturas. Distractores sin falsos positivos: teclado y memoria USB. No se intentó anclar. |
| P12 | 29-nov 21:38 | Bolígrafo anclado y luego movido | No (otros ejemplares) | 75 / 565 (instantáneas) | 6.2 / 1.9 | 9 | Sí | El panel se queda en el sitio original y el bolígrafo aparece desplazado a la derecha: el panel está anclado al espacio, no al objeto (limitación esperada). Error del modelo en la segunda captura: "Libro 59 %" con una caja que ocupa casi todo el encuadre (falso positivo conocido, bitácora §14.21). |

## Resumen de mediciones (3.10 B.6 y B.7)

- **Objetos y escenas (3.10 B)**: ningún objeto ni escena de las pruebas aparece en el dataset. El libro y el bolígrafo son otros ejemplares. Las monedas también son otros ejemplares, aunque de las mismas denominaciones que se usaron en el entrenamiento. El tablero de madera, el vidrio y el escritorio no aparecen en el dataset.
- **Detección en condiciones difíciles**: con poca luz (P08), la detección es intermitente y las confianzas bajan a 49–75 %. Sobre vidrio con reflejo (P09), la moneda pasa de 71 % a quedar bajo el umbral. Con distractores (P11), la moneda se detecta bien (91–97 %), pero aparece un falso positivo de moneda (46 %) sobre una mancha blanca y el bolígrafo rojo y negro no se detecta.

- **Latencia de inferencia (B.6)**:
  - Medición agregada (P05, últimas 100 inferencias): inferencia 155 / 169 / 236 ms (media / mediana / p95); total por fotograma 210 / 216 / 319 ms; **4.4 FPS**.
  - Las lecturas instantáneas de las capturas van de 36 ms (P01, 10.1 FPS) a 565 ms (P12, 1.9 FPS). La latencia varía mucho dentro de la misma sesión.
  - **Hipótesis, no verificada**: el teléfono estaba en modo ahorro de batería o con limitación térmica. Las capturas de 21:24–21:38 muestran el icono de batería en rojo. En las de 22:30–22:41 el icono ya no está en rojo y se ven lecturas de 8.1–9.2 FPS, del orden de los ≈ 8 FPS de la etapa 3. P05 no se repitió, así que no hay una medición de 100 inferencias en esas condiciones.
  - Aun a 4 FPS, la detección es suficiente para seleccionar un objeto inmóvil. La vista de cámara y el panel 3D se dibujan a la frecuencia de ARCore, independientemente de la detección.
- **Selección → panel (B.7)**:
  - 6 colocaciones distintas registradas: libro 10 ms (P01–P02); moneda 3 ms (reemplazo, P04/P07), 10 ms (P06 y primer intento de P10), 0 ms y 7 ms (P10); bolígrafo 9 ms (P12). Máximo 10 ms; la de 0 ms queda por debajo de la resolución de 1 ms.
  - El panel aparece en el siguiente fotograma renderizado, así que para el usuario la colocación es inmediata.
- **Anclaje y permanencia (B.1–B.3)**:
  - Cumplen cerca del objeto (P01, P02, P06, P07, P12): el panel se mantiene al rodear el objeto, al tapar la cámara y al moverse rápido.
  - A distancia (P10) no es fiable: en 1 de 3 intentos el panel se mantuvo; en los otros dos se perdió (ancla PAUSED) o se desplazó lejos.
  - **Hipótesis**: el ancla de una moneda pequeña está sobre pocos puntos de seguimiento, y al alejarse ARCore pierde la referencia o la reubica mal.
- **Justificación**: en condiciones favorables la app se puede usar de forma razonable (colocación inmediata, panel estable y legible, recuperación tras perder el seguimiento).
- **Limitaciones observadas**:
  - FPS variables: 4.4 de media en P05, hasta 9.2 en otras lecturas;
  - permanencia irregular a distancia con objetos pequeños;
  - detección intermitente con poca luz o con reflejos;
  - falsos positivos: libro que ocupa todo el encuadre y moneda sobre manchas blancas;
  - bolígrafos sin detectar cuando su aspecto se aleja del dataset.

## Notas de medición

- **Latencia de inferencia**: tiempo de `Interpreter.run` (LiteRT, CPU, 4 hilos). **Conversión** = YUV → tensor de 256×256. **Total** = desde que ARCore entrega el fotograma hasta tener las detecciones posprocesadas.
- **Selección → panel**: desde el toque sobre el recuadro hasta crear el ancla (incluye el raycast). El panel aparece en el siguiente fotograma renderizado (+16–33 ms a 30–60 Hz, no medido). Si hubo que tocar una superficie (P09), el tiempo incluye la espera del usuario.
- **FPS**: inferencias completadas por segundo. La vista de cámara de ARCore se dibuja a su propia frecuencia, independiente de la detección.
