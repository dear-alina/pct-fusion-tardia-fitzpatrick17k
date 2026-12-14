"""Fase 1, paso 8: detecta la marca de agua «SFS» en el conjunto binario.

La marca (texto blanco «SFS», abajo a la izquierda) se busca con correlación normalizada a varias
escalas contra una plantilla recortada de una imagen del dataset (datos_derivados/plantilla_marca_sfs.npy).
Una imagen se marca si la correlación es >= UMBRAL y la coincidencia está en la esquina inferior izquierda.
El umbral se fijó revisando a ojo los candidatos y una muestra aleatoria de 48 imágenes.

Uso: .venv/Scripts/python scripts/07_marca_agua.py   (correr después de 06)
Salida: columnas `marca_sfs` y `marca_sfs_score` en conjunto_binario_v1.csv + línea en FICHA_DATOS.md
"""
import cv2
import numpy as np
import pandas as pd

from comun import DERIVADOS, FICHA, IMAGENES

CONJUNTO = DERIVADOS / "conjunto_binario_v1.csv"
PLANTILLA = DERIVADOS / "plantilla_marca_sfs.npy"
UMBRAL = 0.5
MARCA_FICHA = "<!-- marca_sfs -->"


def buscar(gris: np.ndarray, plantilla: np.ndarray):
    """Mejor correlación y posición relativa (x, y) de la plantilla en la imagen."""
    alto, ancho = gris.shape
    mejor = (-1.0, 0.0, 0.0)
    for s in np.linspace(0.5, 2.2, 18):
        escala = s * ancho / 480  # la plantilla se recortó de una imagen de ~480 px de ancho
        t = cv2.resize(plantilla, None, fx=escala, fy=escala)
        if t.shape[0] >= alto or t.shape[1] >= ancho or t.shape[0] < 8:
            continue
        _, mx, _, loc = cv2.minMaxLoc(cv2.matchTemplate(gris, t, cv2.TM_CCOEFF_NORMED))
        if mx > mejor[0]:
            mejor = (mx, loc[0] / ancho, loc[1] / alto)
    return mejor


def main():
    df = pd.read_csv(CONJUNTO)
    plantilla = np.load(PLANTILLA).astype(np.float32)
    puntajes, marcas = [], []
    for archivo in df.archivo:
        gris = cv2.imread(str(IMAGENES / archivo), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        score, x, y = buscar(gris, plantilla)
        puntajes.append(round(score, 3))
        marcas.append(int(score >= UMBRAL and x < 0.2 and y > 0.75))
    df["marca_sfs_score"], df["marca_sfs"] = puntajes, marcas
    df.to_csv(CONJUNTO, index=False)

    tabla = df.groupby("clase_estudio").agg(imagenes=("md5hash", "size"), con_sfs=("marca_sfs", "sum"))
    print(tabla.to_string())
    print(f"Total con SFS: {df.marca_sfs.sum()} de {len(df)}")

    detalle = ", ".join(f"{c} {int(n)}/{int(t)}" for c, (t, n) in tabla.iterrows())
    linea = (f"{MARCA_FICHA}\n**Marca «SFS» (scripts/07_marca_agua.py):** {int(df.marca_sfs.sum())} de {len(df)} "
             f"imágenes ({detalle}). Detección por plantilla verificada a ojo; columna `marca_sfs`.\n")
    texto = FICHA.read_text(encoding="utf-8")
    if MARCA_FICHA in texto:
        ini = texto.index(MARCA_FICHA)
        fin = texto.find("\n\n", ini)
        texto = texto[:ini] + texto[fin + 2:] if fin != -1 else texto[:ini]
    FICHA.write_text(texto.rstrip() + "\n\n" + linea, encoding="utf-8")


if __name__ == "__main__":
    main()
