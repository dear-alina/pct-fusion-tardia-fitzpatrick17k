"""Fase 1, paso 4a: empaqueta las imágenes del estudio para correr SelfClean en Colab.

Copia las imágenes que no están excluidas a exportar_selfclean/<clase>/<md5hash>.<ext>
(una carpeta por clase, como espera torchvision.datasets.ImageFolder) y crea un zip.

Uso: .venv/Scripts/python scripts/03_exportar_subconjunto.py
Salida: exportar_selfclean.zip en la raíz del proyecto
"""
import shutil

import pandas as pd

from comun import RAIZ, ESTADO_REGLAS, buscar_imagen

DESTINO = RAIZ / "exportar_selfclean"


def main():
    est = pd.read_csv(ESTADO_REGLAS)
    est = est[(est.estado != "excluida") & est.clase_estudio.notna()]

    if DESTINO.exists():
        shutil.rmtree(DESTINO)
    faltan = []
    for fila in est.itertuples():
        origen = buscar_imagen(fila.md5hash)
        if origen is None:
            faltan.append(fila.md5hash)
            continue
        carpeta = DESTINO / fila.clase_estudio
        carpeta.mkdir(parents=True, exist_ok=True)
        shutil.copy2(origen, carpeta / f"{fila.md5hash}{origen.suffix or '.jpg'}")

    copiadas = len(est) - len(faltan)
    print(f"Copiadas {copiadas} de {len(est)} imágenes en {DESTINO}")
    if faltan:
        print(f"Faltan {len(faltan)} imágenes (ver 00_inventario). Ejemplos: {faltan[:5]}")
    if copiadas:
        zip_path = shutil.make_archive(str(DESTINO), "zip", root_dir=DESTINO)
        print(f"Zip listo para subir a Colab: {zip_path}")


if __name__ == "__main__":
    main()
