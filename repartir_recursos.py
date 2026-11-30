"""Script para repartir imágenes de Recursos a train y val con patrón alternado 3-1, 4-1.

Patrón por ciclo de 9 fotos consecutivas:
  - Fotos 1, 2, 3       -> train (3 fotos)
  - Foto 4              -> val   (la 4.ª)
  - Fotos 5, 6, 7, 8    -> train (4 fotos)
  - Foto 9              -> val   (la 5.ª)
Resultado matemático:
  - 7 de cada 9 a train (77.8 %)
  - 2 de cada 9 a val   (22.2 %)
  - Ideal para fotos continuas/ráfagas: desvincula la consecutividad evitando fuga de datos.

Uso:
  python repartir_recursos.py [--origen Recursos] [--destino data] [--mover]
"""
import argparse
from pathlib import Path
import re
import shutil

EXT_IMG = {".jpg", ".jpeg", ".png", ".bmp"}


def orden_natural(path):
    """Ordena considerando números enteros de forma secuencial (ej. 2 antes de 10)."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


def repartir(origen: Path, destino: Path, mover: bool):
    if not origen.exists():
        raise FileNotFoundError(f"El directorio de origen '{origen}' no existe.")

    # Buscar todas las imágenes válidas
    archivos_img = sorted(
        [p for p in origen.iterdir() if p.is_file() and p.suffix.lower() in EXT_IMG],
        key=orden_natural,
    )

    if not archivos_img:
        raise FileNotFoundError(f"No se encontraron imágenes {EXT_IMG} en '{origen}'.")

    # Preparar directorios de destino (estructura esperada por el proyecto: data/{train,val}/{images,labels})
    for split in ("train", "val"):
        (destino / split / "images").mkdir(parents=True, exist_ok=True)
        (destino / split / "labels").mkdir(parents=True, exist_ok=True)

    accion_fn = shutil.move if mover else shutil.copy2
    nombre_accion = "Moviendo" if mover else "Copiando"

    n_train, n_val = 0, 0
    con_etiqueta = 0

    print(f"\nProcesando {len(archivos_img)} imágenes desde '{origen}' hacia '{destino}' ({nombre_accion})...\n")

    for i, img_path in enumerate(archivos_img):
        # Patrón alternado:
        # i % 9 en (0, 1, 2) -> train (3)
        # i % 9 == 3         -> val   (la 4.ª)
        # i % 9 en (4, 5, 6, 7) -> train (4)
        # i % 9 == 8         -> val   (la 5.ª del bloque)
        es_val = (i % 9) in (3, 8)
        split = "val" if es_val else "train"

        # Destino de imagen
        dst_img = destino / split / "images" / img_path.name
        accion_fn(img_path, dst_img)

        # Si existe el archivo .txt con el mismo nombre, moverlo a labels/
        txt_path = origen / (img_path.stem + ".txt")
        if txt_path.exists():
            dst_txt = destino / split / "labels" / txt_path.name
            accion_fn(txt_path, dst_txt)
            con_etiqueta += 1

        if es_val:
            n_val += 1
        else:
            n_train += 1

    total = len(archivos_img)
    pct_train = (n_train / total) * 100 if total else 0
    pct_val = (n_val / total) * 100 if total else 0

    print("=" * 60)
    print(f"Reparto completado exitosamente:")
    print(f"  - Total procesado: {total} imágenes")
    print(f"  - Train:           {n_train} imágenes ({pct_train:.1f} %)")
    print(f"  - Val:             {n_val} imágenes ({pct_val:.1f} %)")
    print(f"  - Etiquetas (.txt): {con_etiqueta} emparejadas")
    print("=" * 60)
    print(f"Estructura lista en: {destino.resolve()}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Reparto de dataset con patrón 3-1, 4-1.")
    ap.add_argument("--origen", type=str, default="Recursos", help="Carpeta de entrada")
    ap.add_argument("--destino", type=str, default="data", help="Carpeta de salida (data/train y data/val)")
    ap.add_argument("--mover", action="store_true", help="Mueve los archivos en vez de copiarlos")
    args = ap.parse_args()

    repartir(Path(args.origen), Path(args.destino), args.mover)
