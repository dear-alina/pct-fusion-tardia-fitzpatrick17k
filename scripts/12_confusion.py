"""Variables de confusión del conjunto de 5 clases (sem07 diap. 21–23; sem10 diap. 33–35).

Si el fototipo o la marca de agua «SFS» cambian junto con la clase, el modelo puede aprender esa variable en lugar
de la lesión. Se mide la asociación con la prueba χ² de independencia y su tamaño con la V de Cramér
(0 = independencia, 1 = asociación perfecta). La marca se detecta con la misma plantilla y el mismo umbral que
scripts/07_marca_agua.py, que se fijaron a ojo sobre el conjunto binario.

Uso: .venv/Scripts/python scripts/12_confusion.py   (después de 09)
Salidas: datos_derivados/marca_sfs_5clases.csv y una sección en FICHA_DATOS.md (se reemplaza si ya existe).
"""
import importlib.util

import cv2
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from comun import DERIVADOS, FICHA, IMAGENES, RAIZ

CONJUNTO = DERIVADOS / "conjunto_5clases_v2.csv"
SALIDA_MARCA = DERIVADOS / "marca_sfs_5clases.csv"
MARCA_FICHA = "<!-- confusion -->"

_spec = importlib.util.spec_from_file_location("marca_agua", RAIZ / "scripts" / "07_marca_agua.py")
marca_agua = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(marca_agua)


def grupo(x) -> str:
    if pd.isna(x) or x == -1:
        return "desconocido"
    return "I-II" if x <= 2 else "III-IV" if x <= 4 else "V-VI"


def asociacion(tabla: pd.DataFrame) -> dict:
    tabla = tabla.loc[tabla.sum(axis=1) > 0, tabla.sum(axis=0) > 0]
    if min(tabla.shape) < 2:
        return {"chi2": np.nan, "gl": 0, "p": np.nan, "v_cramer": np.nan, "esperadas_menores_5": np.nan}
    x2, p, gl, esperadas = chi2_contingency(tabla.to_numpy(), correction=False)
    v = np.sqrt(x2 / (tabla.to_numpy().sum() * (min(tabla.shape) - 1)))
    return {"chi2": x2, "gl": gl, "p": p, "v_cramer": v,
            "esperadas_menores_5": float((esperadas < 5).mean())}


def detectar_marcas(df: pd.DataFrame) -> pd.DataFrame:
    plantilla = np.load(marca_agua.PLANTILLA).astype(np.float32)
    filas = []
    for md5, archivo in zip(df.md5hash, df.archivo):
        gris = cv2.imread(str(IMAGENES / archivo), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        score, x, y = marca_agua.buscar(gris, plantilla)
        filas.append({"md5hash": md5, "marca_sfs_score": round(score, 3),
                      "marca_sfs": int(score >= marca_agua.UMBRAL and x < 0.2 and y > 0.75)})
    return pd.DataFrame(filas)


def tabla_md(t: pd.DataFrame) -> str:
    cab = "| clase | " + " | ".join(map(str, t.columns)) + " |"
    sep = "|---" * (len(t.columns) + 1) + "|"
    filas = [f"| {i} | " + " | ".join(str(int(v)) for v in r) + " |" for i, r in t.iterrows()]
    return "\n".join([cab, sep, *filas])


def linea(nombre: str, r: dict) -> str:
    if np.isnan(r["chi2"]):
        return f"- **{nombre}:** no se puede calcular (una sola categoría)."
    aviso = (f" {r['esperadas_menores_5']:.0%} de las frecuencias esperadas son < 5: la χ² es aproximada."
             if r["esperadas_menores_5"] > 0.2 else "")
    return (f"- **{nombre}:** χ² = {r['chi2']:.1f}, gl = {r['gl']}, p = {r['p']:.2g}, "
            f"V de Cramér = {r['v_cramer']:.2f}.{aviso}")


def main():
    df = pd.read_csv(CONJUNTO)
    df["grupo_fototipo"] = df.fitzpatrick_scale.map(grupo)

    marcas = detectar_marcas(df)
    marcas.to_csv(SALIDA_MARCA, index=False)
    df = df.merge(marcas, on="md5hash")

    t_fst = pd.crosstab(df.clase, df.grupo_fototipo).drop(columns="desconocido", errors="ignore")
    t_marca = pd.crosstab(df.clase, df.marca_sfs).reindex(columns=[0, 1], fill_value=0)
    t_marca.columns = ["sin_sfs", "con_sfs"]
    r_fst, r_marca = asociacion(t_fst), asociacion(t_marca)
    print(t_fst.to_string(), "\n", r_fst)
    print(t_marca.to_string(), "\n", r_marca)

    fuerte = r_fst["v_cramer"] >= 0.1 if not np.isnan(r_fst["v_cramer"]) else False
    seccion = f"""{MARCA_FICHA}
## Variables de confusión del conjunto de 5 clases

Generado con `scripts/12_confusion.py` (sem07 diap. 21–23; sem10 diap. 33–35). Χ² de independencia y V de Cramér
(0 = independencia; de 0,1 a 0,3, asociación pequeña a moderada; ≥ 0,3, moderada o fuerte).

{linea("Clase × grupo de fototipo", r_fst)}
{linea("Clase × marca «SFS»", r_marca)}

{tabla_md(t_fst)}

{tabla_md(t_marca)}

{"La clase y el fototipo están asociados: el modelo podría usar el tono de piel como atajo. Por eso el F1 por "
 "fototipo se reporta como análisis descriptivo y la asociación se declara como amenaza a la validez interna."
 if fuerte else "La asociación entre clase y fototipo es débil."}
La marca «SFS» se detecta con la plantilla y el umbral de `07_marca_agua.py` (columna en `marca_sfs_5clases.csv`).
Revisión visual (4-12-2026): 8 de 8 imágenes de liquen plano marcadas tienen la marca de verdad. En la revisión
del 5-12-2026 la marca se vio también en imágenes de PCT, fotodermatosis y penfigoide gestacional.

**Mitigación:** la marca siempre empieza por debajo del 86,8 % de la altura. `scripts/10_paquete_colab.py` recorta el
mismo 15 % inferior de **todas** las imágenes, de todas las clases y también de la piel sana, antes de entrenar. En el
paquete recortado, el detector no encuentra la marca en ninguna esquina.
"""
    texto = FICHA.read_text(encoding="utf-8")
    if MARCA_FICHA in texto:
        inicio = texto.index(MARCA_FICHA)
        siguiente = texto.find("<!-- ", inicio + len(MARCA_FICHA))
        resto = texto[siguiente:] if siguiente != -1 else ""
        texto = texto[:inicio].rstrip() + "\n" + ("\n" + resto if resto else "")
    FICHA.write_text(texto.rstrip() + "\n\n" + seccion, encoding="utf-8")
    print(f"Sección escrita en {FICHA}")


if __name__ == "__main__":
    main()
