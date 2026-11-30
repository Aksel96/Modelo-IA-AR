"""Selecciona y descarga candidatas a imágenes de FONDO desde COCO 2017 (train) para el dataset del detector.

Criterio (sobre las anotaciones de instancias de COCO):
  - escena de interior: al menos 2 anotaciones de las supercategorías furniture, electronic, appliance, kitchen o indoor;
  - SIN ninguna de las clases del proyecto anotadas en COCO (laptop, book, mouse) ni personas;
  - sin vehículos, animales, deportes ni objetos de exterior (para quedarnos con interiores).
  COCO no anota bolígrafos ni monedas: las candidatas necesitan revisión visual antes de usarlas.
Prioridad "escritorio": las que contienen tv, keyboard, remote o cell phone (parecidas a las escenas que fallan en la app).

Uso (desde la raíz del repo; las anotaciones ya extraídas en Recursos/coco/):
    python -B diagnostico/fondo_coco/seleccionar_descargar.py [--n 600] [--n-escritorio 400] [--semilla 0]
Salida (Recursos/, fuera de git): Recursos/fondo_coco/imagenes/coco_<id>.jpg y Recursos/fondo_coco/manifiesto.csv
"""
import argparse
import csv
import json
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
ANOT = RAIZ / "Recursos" / "coco" / "instances_train2017.json"
SALIDA = RAIZ / "Recursos" / "fondo_coco"
INTERIOR = {"furniture", "electronic", "appliance", "kitchen", "indoor"}
EXCLUIR_SUPER = {"person", "vehicle", "outdoor", "animal", "sports"}
EXCLUIR_CAT = {"laptop", "book", "mouse"}
ESCRITORIO = {"tv", "keyboard", "remote", "cell phone"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--n-escritorio", type=int, default=400)
    ap.add_argument("--semilla", type=int, default=0)
    a = ap.parse_args()

    coco = json.loads(ANOT.read_text(encoding="utf-8"))
    cat = {c["id"]: c for c in coco["categories"]}
    lic = {l["id"]: l["name"] for l in coco["licenses"]}
    por_img = {}
    for an in coco["annotations"]:
        por_img.setdefault(an["image_id"], []).append(cat[an["category_id"]])
    escritorio, resto = [], []
    for im in coco["images"]:
        cs = por_img.get(im["id"], [])
        if not cs:
            continue
        nombres = {c["name"] for c in cs}
        supers = {c["supercategory"] for c in cs}
        if nombres & EXCLUIR_CAT or supers & EXCLUIR_SUPER:
            continue
        if sum(c["supercategory"] in INTERIOR for c in cs) < 2:
            continue
        (escritorio if nombres & ESCRITORIO else resto).append((im, sorted(nombres)))
    print(f"Candidatas que cumplen el criterio: escritorio {len(escritorio)}, resto {len(resto)}")

    rnd = random.Random(a.semilla)
    rnd.shuffle(escritorio); rnd.shuffle(resto)
    n_esc = min(a.n_escritorio, len(escritorio))
    elegidas = [(im, ns, "escritorio") for im, ns in escritorio[:n_esc]] + \
               [(im, ns, "interior") for im, ns in resto[: a.n - n_esc]]

    carpeta = SALIDA / "imagenes"
    carpeta.mkdir(parents=True, exist_ok=True)

    def bajar(item):
        im = item[0]
        destino = carpeta / f"coco_{im['id']:012d}.jpg"
        if not destino.exists():
            req = urllib.request.Request(im["coco_url"], headers={"User-Agent": "dataset-downloader"})
            with urllib.request.urlopen(req, timeout=60) as r:
                destino.write_bytes(r.read())
        return destino.name

    with ThreadPoolExecutor(8) as ex:
        nombres = list(ex.map(bajar, elegidas))

    with open(SALIDA / "manifiesto.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["archivo", "coco_id", "grupo", "ancho", "alto", "licencia", "flickr_url", "coco_url", "categorias_coco"])
        for (im, ns, grupo), nombre in zip(elegidas, nombres):
            w.writerow([nombre, im["id"], grupo, im["width"], im["height"], lic[im["license"]],
                        im.get("flickr_url", ""), im["coco_url"], ";".join(ns)])
    print(f"Descargadas {len(nombres)} en {carpeta}; manifiesto en {SALIDA / 'manifiesto.csv'}")


if __name__ == "__main__":
    main()
