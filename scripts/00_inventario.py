"""Fase 0: comprueba qué imágenes del CSV están en imagenes/ y si se pueden abrir.

Uso: .venv/Scripts/python scripts/00_inventario.py
Salida: datos_derivados/inventario_imagenes.csv
"""
import pandas as pd
from PIL import Image

from comun import F17K_CSV, IMAGENES, INVENTARIO, DERIVADOS, buscar_imagen, indice_imagenes


def main():
    if not IMAGENES.exists():
        raise SystemExit(f"No existe la carpeta {IMAGENES}. Mueve ahí las imágenes del dataset.")

    df = pd.read_csv(F17K_CSV)
    filas = []
    for md5 in df["md5hash"]:
        ruta = buscar_imagen(md5)
        fila = {"md5hash": md5, "archivo": "", "estado": "falta", "ancho": "", "alto": "", "modo": ""}
        if ruta is not None:
            fila["archivo"] = str(ruta.relative_to(IMAGENES))
            try:
                with Image.open(ruta) as im:
                    im.verify()
                with Image.open(ruta) as im:
                    fila.update(ancho=im.width, alto=im.height, modo=im.mode, estado="ok")
            except Exception as e:  # imagen corrupta o formato raro
                fila["estado"] = f"ilegible: {type(e).__name__}"
        filas.append(fila)

    inv = pd.DataFrame(filas)
    DERIVADOS.mkdir(exist_ok=True)
    inv.to_csv(INVENTARIO, index=False)

    esperados = set(df["md5hash"].str.lower())
    sobrantes = [p.name for k, p in indice_imagenes().items() if k not in esperados]

    print(f"Filas en el CSV: {len(df)}")
    print(inv["estado"].value_counts().to_string())
    print(f"Archivos en imagenes/ que no están en el CSV: {len(sobrantes)}")
    if sobrantes:
        print("  ejemplos:", sobrantes[:5])
    print(f"Guardado en {INVENTARIO}")


if __name__ == "__main__":
    main()
