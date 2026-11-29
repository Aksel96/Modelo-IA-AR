"""Prepara las imágenes de fondo de COCO aprobadas por el usuario para repartirlas con repartir_recursos.py.

Quita las descartadas en la revisión visual (números de las hojas de contacto = columna 'numero' de
puntuaciones.csv), ordena las restantes por id de COCO (independiente del score) y las copia renombradas a
fondo_001.jpg ... en Recursos/fondo_coco/reparto/ (sin .txt: solo fondo). Escribe fondo_mapeo.csv con el
origen y la licencia de cada una (atribuciones).

Uso:  python -B diagnostico/fondo_coco/preparar_reparto.py --descartar 185 293 393 409 545
Después: python repartir_recursos.py --origen Recursos/fondo_coco/reparto --destino data   (copia, patrón 3-1/4-1)
"""
import argparse
import csv
import shutil
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
BASE = RAIZ / "Recursos" / "fondo_coco"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--descartar", type=int, nargs="*", default=[])
    a = ap.parse_args()
    punt = list(csv.DictReader(open(BASE / "puntuaciones.csv", encoding="utf-8")))
    manif = {f["archivo"]: f for f in csv.DictReader(open(BASE / "manifiesto.csv", encoding="utf-8"))}
    descartadas = {f["archivo"] for f in punt if int(f["numero"]) in set(a.descartar)}
    assert len(descartadas) == len(set(a.descartar)), "algún número de descarte no existe"
    numero = {f["archivo"]: f["numero"] for f in punt}
    aprobadas = sorted(f for f in manif if f not in descartadas)

    destino = BASE / "reparto"
    if destino.exists() and any(destino.iterdir()):
        raise SystemExit(f"{destino} no está vacía; no se sobrescribe nada")
    destino.mkdir(exist_ok=True)
    filas = []
    for i, nombre in enumerate(aprobadas, 1):
        nuevo = f"fondo_{i:03d}.jpg"
        shutil.copy2(BASE / "imagenes" / nombre, destino / nuevo)
        m = manif[nombre]
        filas.append([nuevo, nombre, m["coco_id"], numero[nombre], m["grupo"], m["licencia"], m["flickr_url"], m["coco_url"]])
    with open(BASE / "fondo_mapeo.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["fondo", "archivo_coco", "coco_id", "numero_hoja", "grupo", "licencia", "flickr_url", "coco_url"])
        w.writerows(filas)
    print(f"Descartadas {len(descartadas)}: {sorted(descartadas)}")
    print(f"Copiadas {len(filas)} a {destino}; mapeo en {BASE / 'fondo_mapeo.csv'}")


if __name__ == "__main__":
    main()
