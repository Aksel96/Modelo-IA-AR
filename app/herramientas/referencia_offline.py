"""Etapa 2 de la app: referencia de inferencia offline para comparar el .tflite en Python y en el teléfono.

Elige 5 imágenes de val (una por clase; moneda y laptop con rotación EXIF para probar la orientación), las procesa
con el MISMO cargador que el entrenamiento (data.py, APLICAR_EXIF=1) y el .tflite entregado, aplica el posprocesado
de la app (score >= 0.5, NMS por clase con IoU 0.45, máx. 20) y escribe:
  app/android/app/src/debug/assets/pruebas/referencia.json  + copia de los JPEG originales (sin modificar).
Esa carpeta está en .gitignore: las imágenes del dataset nunca se suben al repositorio.

Uso (desde la raíz del repo, .venv de Windows):  APLICAR_EXIF=1 python -B app/herramientas/referencia_offline.py
"""
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
import numpy as np
import tensorflow as tf

import config as C
assert C.APLICAR_EXIF, "Ejecutar con APLICAR_EXIF=1 (marco de entrenamiento de los modelos de la app)"
from data import _leer_orientacion, dataset_solo_imagenes, listar_muestras

# El modelo (archivo y etiquetas, en archivo/) se toma de config_inferencia.json: una sola fuente para la app.
_CONFIG = json.loads((RAIZ / "app" / "recursos" / "config_inferencia.json").read_text(encoding="utf-8"))
TFLITE = RAIZ / "archivo" / _CONFIG["modelo"]["archivo"]
SALIDA = RAIZ / "app" / "android" / "app" / "src" / "debug" / "assets" / "pruebas"
CFG = _CONFIG["posprocesado"]
ETIQUETAS = (RAIZ / "archivo" / _CONFIG["modelo"]["etiquetas"]).read_text(encoding="utf-8").split()


def elegir(rutas, gts):
    """Una imagen por clase (el prefijo del nombre es la clase)."""
    preferencia = {"moneda": 6, "laptop": 3}                 # orientación EXIF deseada
    elegidas, primera = {}, {}
    for i, r in enumerate(rutas):
        clase = Path(r).stem.rsplit("_", 1)[0]
        primera.setdefault(clase, i)                         # respaldo si ninguna cumple el criterio
        if clase in elegidas:
            continue
        n_obj = int((gts[i, :, 0] >= 0).sum())
        if clase in preferencia:
            if _leer_orientacion(r) == preferencia[clase]:
                elegidas[clase] = i
        elif n_obj >= 2:
            elegidas[clase] = i
    return [elegidas.get(c, primera[c]) for c in C.CLASES]


def posprocesar(cajas, scores):
    dets = []
    for c in range(1, len(ETIQUETAS)):
        s = scores[:, c]
        m = s >= CFG["umbral_score_defecto"]
        if not m.any():
            continue
        idx = tf.image.non_max_suppression(cajas[m], s[m], CFG["max_detecciones"], CFG["umbral_nms_iou"]).numpy()
        dets += [{"clase": c, "nombre": ETIQUETAS[c], "score": round(float(s[m][j]), 5),
                  "caja_yxyx": [round(float(v), 5) for v in cajas[m][j]]} for j in idx]
    dets.sort(key=lambda d: -d["score"])
    return dets[: CFG["max_detecciones"]]


def main():
    rutas, gts = listar_muestras("val")
    sel = elegir(rutas, gts)
    it = tf.lite.Interpreter(model_path=str(TFLITE))
    it.allocate_tensors()
    ent = it.get_input_details()[0]
    sal = it.get_output_details()
    i_box = next(d["index"] for d in sal if d["shape"][-1] == 4)
    i_sc = next(d["index"] for d in sal if d["shape"][-1] == len(ETIQUETAS))

    SALIDA.mkdir(parents=True, exist_ok=True)
    imgs = np.concatenate([b.numpy() for b in dataset_solo_imagenes([rutas[i] for i in sel])])
    resultado = {"modelo_sha256": hashlib.sha256(TFLITE.read_bytes()).hexdigest(), "posprocesado": CFG, "imagenes": []}
    for k, i in enumerate(sel):
        it.set_tensor(ent["index"], imgs[k:k + 1].astype(np.float32))
        it.invoke()
        dets = posprocesar(it.get_tensor(i_box)[0], it.get_tensor(i_sc)[0])
        nombre = Path(rutas[i]).name
        shutil.copyfile(rutas[i], SALIDA / nombre)
        # Tensor de entrada exacto de Python (float32 little-endian, [256,256,3] RGB en [0,1]) para separar modelo y preprocesado.
        imgs[k].astype("<f4").tofile(SALIDA / (Path(nombre).stem + ".bin"))
        gt = [{"clase": int(g[0]) + 1, "caja_yxyx": [round(float(g[2] - g[4] / 2), 5), round(float(g[1] - g[3] / 2), 5),
                                                      round(float(g[2] + g[4] / 2), 5), round(float(g[1] + g[3] / 2), 5)]}
              for g in gts[i] if g[0] >= 0]
        resultado["imagenes"].append({"archivo": nombre, "orientacion_exif": _leer_orientacion(rutas[i]),
                                      "gt": gt, "detecciones": dets})
        print(f"{nombre:<20} EXIF {_leer_orientacion(rutas[i])}  GT {len(gt)}  detecciones {len(dets)}: "
              + ", ".join(f"{d['nombre']} {d['score']:.2f}" for d in dets))
    (SALIDA / "referencia.json").write_text(json.dumps(resultado, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Escrito:", SALIDA / "referencia.json")


if __name__ == "__main__":
    main()
