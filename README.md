# Modelo-IA-AR: detector de objetos desde cero y app de realidad aumentada

Proyecto escolar de Inteligencia Artificial con dos partes:

1. **Detector de objetos SSD-MobileNetV2 entrenado desde cero** (`weights=None`, sin pesos de ImageNet). Reconoce 5 clases: `boligrafo, laptop, libro, moneda, mouse`. Se exporta a TFLite.
2. **App Android de realidad aumentada** ([`app/`](app/README.md)). Ejecuta el detector en el teléfono, permite seleccionar un objeto y coloca un panel 3D con su ficha, anclado al espacio con ARCore.

**Modelo final: Run 9** ([`archivo/detector_m9.tflite`](archivo/detector_m9.tflite)).
- mAP@0.5 = **0.850** en validación (`.tflite`: 0.849).
- AP por clase: bolígrafo 0.553, laptop 0.979, libro 0.876, moneda 0.957, mouse 0.885.
- Umbral por defecto en la app: 0.4.

## Estructura del repositorio

| Ruta | Contenido |
|---|---|
| `config.py` | Clases, geometría de anchors (2046 anchors a 256×256), rutas, hiperparámetros y banderas por variable de entorno. |
| `anchors.py`, `data.py`, `model.py`, `losses.py` | Anchors y codificación de cajas; carga YOLO con orientación EXIF y aumentos (flip, zoom, brillo, contraste, mosaico 2×2); modelo SSD; pérdida Smooth L1 + CE con *hard negative mining* 3:1. |
| `train.py`, `evaluate.py`, `export_tflite.py` | Entrenamiento, evaluación (NMS por clase, precisión, recall, mAP@0.5) y exportación a TFLite. |
| `recalibrar_bn.py` | Recalibra las estadísticas de BatchNorm de un checkpoint (diagnóstico del Run 5). |
| `verificar_dataset.py`, `repartir_recursos.py` | Conteo de imágenes y cajas por clase; reparto de fotos a `data/{train,val}` en bloques 3-1/4-1 (evita fuga entre fotos de una misma ráfaga). |
| `generar_dataset_sintetico.py` | Dataset sintético para probar el pipeline. No sirve para entrenar un detector real. |
| `tests/` | Tests `unittest` (EXIF, recalibración de BN, momentum de BN, mosaico). No entrenan. |
| `archivo/` | Modelos de cada run (`best_mN.keras`), historiales, salidas de `evaluate.py` y los `.tflite` entregados a la app. |
| `diagnostico/` | Scripts y salidas de los diagnósticos y verificaciones citados en la bitácora. |
| `app/` | App Android: código, recursos, plan, bitácora y pruebas de RA. Ver [`app/README.md`](app/README.md). |
| `BITACORA_REENTRENAMIENTO.md` | Registro histórico de experimentos, resultados y decisiones del modelo. |
| `data/` | Dataset en formato YOLO. **No está en el repositorio**: se entrega aparte como `.zip`. |

## Dataset

- **Fotos propias**: 1,410 fotos tomadas y etiquetadas por el equipo, con una sola clase por foto y de 1 a 8 objetos.
- **Fondos de COCO**: 595 imágenes de COCO 2017 sin objetos de las clases, sin `.txt` (cuentan como solo fondo). Licencias y URL en `fondo_mapeo.csv`, dentro del `.zip`.
- **Reparto**:
  - train: 1,560 imágenes (463 fondos);
  - val: 445 imágenes (132 fondos).
- **Estructura**: `data/{train,val}/images/*.jpg` y `data/{train,val}/labels/*.txt`. Cada línea es `clase cx cy w h`, normalizado a [0,1], con la clase como índice de `CLASES` en `config.py`.

## Instalación

Python 3.10 o superior y TensorFlow ≥ 2.15. El entrenamiento con GPU se hizo en WSL2 Ubuntu (RTX 4060), porque TensorFlow ≥ 2.11 no usa la GPU en Windows nativo.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducir el modelo final (Run 9)

```bash
APLICAR_EXIF=1 BN_MOMENTUM_BACKBONE=0.99 MOSAICO_P=0.5 python train.py --epocas 150 --semilla 42
APLICAR_EXIF=1 python evaluate.py --score 0.5
python export_tflite.py --cuantizar          # salida/detector.tflite + salida/labels.txt
```

| Variable / opción | Efecto |
|---|---|
| `APLICAR_EXIF=1` | Aplica la orientación EXIF antes del redimensionado. Las etiquetas están en el marco de la imagen orientada. Hay que usar el mismo valor al entrenar y al evaluar. |
| `BN_MOMENTUM_BACKBONE=0.99` | Momentum de BatchNorm del backbone. Con el 0.999 de Keras, las estadísticas no convergían y la métrica quedaba falseada (Runs 1–5). |
| `MOSAICO_P=0.5` | Probabilidad del aumento de mosaico 2×2. |
| `--semilla N` | Fija los pesos iniciales y el orden del barajado. No reproduce los aumentos aleatorios ni la GPU. |

`train.py` sobrescribe `salida/best_model.keras` e `historial.csv`: hay que archivar los del run anterior en `archivo/` antes de entrenar. Los tests se corren con `python -B -m unittest tests.test_exif tests.test_recalibrar_bn tests.test_bn_momentum tests.test_mosaico -v`.

## Salida del TFLite (contrato con la app)

- **Entrada**: `[1, 256, 256, 3]` float32 en [0,1], RGB. La imagen debe ir **orientada** y redimensionada sin conservar la proporción; la normalización va dentro del modelo.
- **Salidas**, identificadas por su forma (el orden de los tensores puede variar):
  - `scores [1, 2046, 6]`: el índice 0 es el fondo;
  - `boxes [1, 2046, 4]`: `ymin, xmin, ymax, xmax`, normalizadas.
- **NMS por clase** con IoU 0.45, fuera del grafo (lo aplica la app). Contrato completo en `app/recursos/config_inferencia.json`.

## Historia de los entrenamientos

| Run | Cambio principal | mAP@0.5 (val) |
|---|---|---|
| 1–4 | Base, ajustes de anchors y zoom | 0.000 → 0.065 (sin registros reproducibles) |
| 5 | Orientación EXIF | 0.055 (0.283 con BN recalibrado) |
| 6 | Momentum de BN 0.99 + EXIF | 0.877 |
| 7 | Momentum de BN 0.99 sin EXIF (control) | 0.810 |
| 8 | + mosaico 2×2 | 0.893 |
| 9 | + 595 fondos de COCO | **0.850** en la val nueva con fondos (m6 0.776 y m8 0.774 en esa misma val) |

El Run 9 reduce los falsos positivos en escenas sin objetos: tiene algún FP ≥ 0.5 en 15 de 132 imágenes de fondo de val, frente a 113 del Run 8. El detalle de cada experimento está en [`BITACORA_REENTRENAMIENTO.md`](BITACORA_REENTRENAMIENTO.md).

**Limitaciones conocidas**:
- bolígrafo es la clase débil (AP 0.553);
- recall bajo en escenas reales muy distintas del dataset;
- cajas holgadas;
- falsos positivos residuales (bolígrafo en la barra de un monitor, mouse en el piso);
- un solo entrenamiento por condición y sin conjunto de prueba independiente (decisión del equipo).

## Licencia

Código, modelo y catálogo: MIT ([`LICENSE`](LICENSE)). Las atribuciones de terceros (bibliotecas y COCO 2017) están en [`app/recursos/LICENCIAS_Y_ATRIBUCIONES.md`](app/recursos/LICENCIAS_Y_ATRIBUCIONES.md). El uso de asistentes de IA en el proyecto se declara en `DeclaracionUsoIA.md`.
