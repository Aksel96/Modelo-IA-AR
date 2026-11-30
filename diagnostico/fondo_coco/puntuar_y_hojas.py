"""Puntúa las candidatas de fondo de COCO con un .tflite del proyecto y genera hojas de contacto para revisarlas.

Cada imagen se carga con el MISMO cargador que el entrenamiento (data.py, APLICAR_EXIF=1) y pasa por el .tflite con el
posprocesado de la app (score >= umbral, NMS por clase IoU 0.45). Como son imágenes de fondo, TODA detección es un
falso positivo; se ordenan de mayor a menor score máximo (las más confusas primero = las más útiles para entrenar).

Uso (desde la raíz del repo, .venv de Windows):
    APLICAR_EXIF=1 python -B diagnostico/fondo_coco/puntuar_y_hojas.py [--modelo archivo/detector_m8.tflite]
Salida (Recursos/fondo_coco/, fuera de git): puntuaciones.csv y hojas/hoja_NN.png (48 miniaturas numeradas por hoja).
"""
import argparse
import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFont, ImageOps

import config as C
assert C.APLICAR_EXIF, "Ejecutar con APLICAR_EXIF=1 (marco de entrenamiento de los modelos)"
from data import dataset_solo_imagenes

BASE = RAIZ / "Recursos" / "fondo_coco"
COLORES = {"boligrafo": "red", "laptop": "dodgerblue", "libro": "lime", "moneda": "gold", "mouse": "magenta"}
COLS, FILAS, LADO = 8, 6, 220


def detectar(it, img, etiquetas, umbral, iou=0.45, maximo=20):
    ent, sal = it.get_input_details(), it.get_output_details()
    it.set_tensor(ent[0]["index"], img[None].astype(np.float32)); it.invoke()
    cajas = it.get_tensor(next(d["index"] for d in sal if d["shape"][-1] == 4))[0]
    scores = it.get_tensor(next(d["index"] for d in sal if d["shape"][-1] == len(etiquetas)))[0]
    dets = []
    for c in range(1, len(etiquetas)):
        s = scores[:, c]; m = s >= umbral
        if not m.any():
            continue
        idx = np.where(m)[0]
        sel = tf.image.non_max_suppression(cajas[idx], s[idx], maximo, iou).numpy()
        dets += [(float(s[idx[k]]), etiquetas[c], cajas[idx[k]]) for k in sel]
    dets.sort(key=lambda d: -d[0])
    return dets[:maximo], float(scores[:, 1:].max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="archivo/detector_m8.tflite")
    ap.add_argument("--etiquetas", default="archivo/labels_m8.txt")
    ap.add_argument("--umbral", type=float, default=0.3, help="umbral para dibujar/contar detecciones (la app usa 0.5)")
    a = ap.parse_args()
    etiquetas = (RAIZ / a.etiquetas).read_text(encoding="utf-8").split()
    it = tf.lite.Interpreter(model_path=str(RAIZ / a.modelo)); it.allocate_tensors()

    rutas = sorted(str(p) for p in (BASE / "imagenes").glob("*.jpg"))
    imgs = np.concatenate([b.numpy() for b in dataset_solo_imagenes(rutas)])
    filas = []
    for r, img in zip(rutas, imgs):
        dets, smax = detectar(it, img, etiquetas, a.umbral)
        filas.append((Path(r).name, smax, dets))
    filas.sort(key=lambda f: -f[1])

    with open(BASE / "puntuaciones.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["numero", "archivo", "score_max", "n_det_0.5", "n_det_umbral", "detecciones"])
        for n, (nombre, smax, dets) in enumerate(filas, 1):
            w.writerow([n, nombre, f"{smax:.3f}", sum(d[0] >= 0.5 for d in dets), len(dets),
                        "; ".join(f"{e} {s:.2f}" for s, e, _ in dets)])
    s = np.array([f[1] for f in filas])
    print(f"{len(filas)} imágenes | con detección >= 0.5 (umbral de la app): {(s >= 0.5).sum()} | >= 0.3: {(s >= 0.3).sum()}")
    for e in etiquetas[1:]:
        print(f"  primera detección = {e:10s}: {sum(1 for f in filas if f[2] and f[2][0][1] == e and f[2][0][0] >= 0.5)}")

    hojas = BASE / "hojas"; hojas.mkdir(exist_ok=True)
    fuente = ImageFont.truetype("arialbd.ttf", 22) if os.name == "nt" else ImageFont.load_default()
    chica = ImageFont.truetype("arial.ttf", 15) if os.name == "nt" else ImageFont.load_default()
    por_hoja = COLS * FILAS
    for h in range(0, len(filas), por_hoja):
        lienzo = Image.new("RGB", (COLS * LADO, FILAS * LADO), "white")
        for k, (nombre, smax, dets) in enumerate(filas[h:h + por_hoja]):
            im = ImageOps.exif_transpose(Image.open(BASE / "imagenes" / nombre)).convert("RGB")
            im.thumbnail((LADO - 6, LADO - 30))
            celda = Image.new("RGB", (LADO, LADO), "white"); celda.paste(im, (3, 27))
            d = ImageDraw.Draw(celda)
            for sc, e, (y0, x0, y1, x1) in dets[:3]:        # cajas en coordenadas normalizadas de la imagen
                W, H = im.size
                d.rectangle([3 + x0 * W, 27 + y0 * H, 3 + x1 * W, 27 + y1 * H], outline=COLORES[e], width=2)
            n = h + k + 1
            texto = f"{dets[0][1]} {dets[0][0]:.2f}" if dets else "-"
            d.text((4, 2), f"{n}", fill="black", font=fuente)
            d.text((60, 6), texto, fill="black", font=chica)
            lienzo.paste(celda, ((k % COLS) * LADO, (k // COLS) * LADO))
        lienzo.save(hojas / f"hoja_{h // por_hoja + 1:02d}.png")
    print(f"Hojas en {hojas}")


if __name__ == "__main__":
    main()
