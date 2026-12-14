"""Fase 1, paso 7: conjunto binario PCT vs imitadores con 5 pliegues agrupados.

1. Toma las imágenes `incluida` de etiquetas_estudio_v1.csv (salida de 05), sin liquen plano.
2. Une grupos de casi-duplicados: los de CleanPatrick más los pares de SelfClean con distancia
   <= UMBRAL_SELFCLEAN. SelfClean solo se usa para duplicados: sus rankings de error de etiqueta y
   de fuera de tema no coincidieron con CleanPatrick (AUROC 0,49) y no se usan.
3. Asigna 5 pliegues estratificados por clase y agrupados (StratifiedGroupKFold), de modo que
   ningún grupo de duplicados quede repartido entre entrenamiento y prueba.

Uso: .venv/Scripts/python scripts/06_conjunto_binario.py
Salidas: datos_derivados/conjunto_binario_v1.csv y una sección añadida a FICHA_DATOS.md
"""
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from comun import DERIVADOS, ETIQUETAS_FINALES, FICHA, IMAGENES, UnionFind, buscar_imagen

SALIDA = DERIVADOS / "conjunto_binario_v1.csv"
SELFCLEAN_DUP = DERIVADOS / "selfclean" / "selfclean_duplicados.csv"
UMBRAL_SELFCLEAN = 0.01
N_PLIEGUES = 5
SEMILLA = 42
IMITADORES = ["pseudoporfiria", "epidermolisis_ampollosa", "penfigoide_gestacional", "fotodermatosis"]
MARCA_FICHA = "<!-- conjunto_binario -->"




def main():
    et = pd.read_csv(ETIQUETAS_FINALES)
    df = et[(et.final == "incluida") & et.clase_estudio.isin(["PCT"] + IMITADORES)].copy()
    df["etiqueta_binaria"] = (df.clase_estudio == "PCT").astype(int)

    # Grupos: cada imagen parte en su grupo de CleanPatrick; SelfClean une grupos adicionales.
    uf = UnionFind()
    for m, g in zip(df.md5hash, df.grupo_duplicados):
        uf.unir(f"img:{m}", f"cp:{int(g)}")
    presentes = set(df.md5hash)
    pares = pd.read_csv(SELFCLEAN_DUP)
    pares = pares[(pares.score <= UMBRAL_SELFCLEAN) & pares.md5hash_a.isin(presentes) & pares.md5hash_b.isin(presentes)]
    grupos_cp = dict(zip(df.md5hash, df.grupo_duplicados))
    nuevos = sum(grupos_cp[a] != grupos_cp[b] for a, b in zip(pares.md5hash_a, pares.md5hash_b))
    for a, b in zip(pares.md5hash_a, pares.md5hash_b):
        uf.unir(f"img:{a}", f"img:{b}")
    raiz = {m: uf.buscar(f"img:{m}") for m in df.md5hash}
    ids = {r: i for i, r in enumerate(sorted(set(raiz.values())))}
    df["grupo_final"] = df.md5hash.map(lambda m: ids[raiz[m]])

    clases_por_grupo = df.groupby("grupo_final").etiqueta_binaria.nunique()
    grupos_mixtos = int((clases_por_grupo > 1).sum())

    sgkf = StratifiedGroupKFold(n_splits=N_PLIEGUES, shuffle=True, random_state=SEMILLA)
    df["pliegue"] = -1
    for k, (_, prueba) in enumerate(sgkf.split(df, df.etiqueta_binaria, groups=df.grupo_final)):
        df.iloc[prueba, df.columns.get_loc("pliegue")] = k

    # Comprobaciones: cada grupo en un solo pliegue, todas las imágenes existen.
    assert (df.groupby("grupo_final").pliegue.nunique() == 1).all(), "un grupo quedó en dos pliegues"
    df["archivo"] = [str(buscar_imagen(m).relative_to(IMAGENES)) if buscar_imagen(m) else "" for m in df.md5hash]
    faltan = (df.archivo == "").sum()

    cols = ["md5hash", "archivo", "etiqueta_binaria", "clase_estudio", "pliegue", "grupo_final",
            "grupo_duplicados", "fitzpatrick_scale", "fitzpatrick_centaur", "fst_concordante", "fuente",
            "subcarpeta_url", "label", "avisos", "url"]
    df = df[cols].sort_values(["pliegue", "etiqueta_binaria", "md5hash"])
    df.to_csv(SALIDA, index=False)

    por_pliegue = pd.crosstab(df.pliegue, df.clase_estudio)
    por_pliegue["total"] = por_pliegue.sum(axis=1)
    fst = pd.crosstab(df.clase_estudio, df.fitzpatrick_scale.map(lambda x: "desc." if x == -1 else f"FST {x}"))
    escribir_ficha(df, por_pliegue, fst, len(pares), nuevos, grupos_mixtos)

    print(f"Imágenes: {len(df)} (PCT {df.etiqueta_binaria.sum()}, imitadores {(df.etiqueta_binaria == 0).sum()})")
    print(f"Pares SelfClean <= {UMBRAL_SELFCLEAN}: {len(pares)}; unen grupos distintos de CleanPatrick: {nuevos}")
    print(f"Grupos finales: {df.grupo_final.nunique()} (con PCT e imitadores a la vez: {grupos_mixtos})")
    print(f"Imágenes sin archivo: {faltan}")
    print(por_pliegue.to_string())
    print(f"Guardado en {SALIDA}")


def tabla_md(t: pd.DataFrame) -> str:
    t = t.reset_index()
    filas = ["| " + " | ".join(map(str, t.columns)) + " |", "|" + "---|" * len(t.columns)]
    filas += ["| " + " | ".join(map(str, r)) + " |" for r in t.itertuples(index=False)]
    return "\n".join(filas)


def escribir_ficha(df, por_pliegue, fst, n_pares, nuevos, mixtos):
    fuentes = ", ".join(f"{f} {n}" for f, n in df.fuente.value_counts().items())
    seccion = f"""{MARCA_FICHA}
## Conjunto binario PCT vs imitadores (v1)

Generado con `scripts/06_conjunto_binario.py` → `datos_derivados/conjunto_binario_v1.csv`.

- Clase positiva (1): PCT, {int(df.etiqueta_binaria.sum())} imágenes.
- Clase negativa (0): imitadores clínicos, {int((df.etiqueta_binaria == 0).sum())} imágenes
  ({", ".join(f"{c} {n}" for c, n in df[df.etiqueta_binaria == 0].clase_estudio.value_counts().items())}).
- Liquen plano no forma parte de esta tarea (no es imitador de la PCT).

### Uso de SelfClean
SelfClean (Gröger et al., 2024) se ejecutó sobre las 1.011 imágenes no excluidas (DINO, 100 épocas,
RTX 4050). Solo se usa su ranking de **casi-duplicados**:
- {n_pares} pares con distancia ≤ {UMBRAL_SELFCLEAN} entre imágenes de este conjunto; {nuevos} unen grupos que
  CleanPatrick había separado. En una revisión visual del top de esos pares, la mayoría eran la misma foto
  recortada o con marca de agua.
- Los grupos de CleanPatrick y SelfClean se fusionan (unión transitiva) en `grupo_final`. Unir de más solo hace
  los grupos algo más grandes; no excluye imágenes. Grupos con PCT e imitadores a la vez: {mixtos}.

**No se usan** sus rankings de error de etiqueta ni de fuera de tema:
- Error de etiqueta: no coincide con CleanPatrick (AUROC 0,49; correlación de rangos 0,05), coherente con la
  baja precisión reportada para esta tarea (AUROC 0,57 en CleanPatrick).
- Fuera de tema: en la revisión visual del top 12, casi todas eran imágenes válidas de piel con lesión.

### Pliegues (validación cruzada estratificada y agrupada, semilla {SEMILLA})
Ningún grupo de duplicados aparece en más de un pliegue.

{tabla_md(por_pliegue)}

### Fototipo (descriptivo)
{tabla_md(fst)}

### Riesgo de atajo detectado
En la revisión visual de pares de SelfClean aparecieron imágenes con la marca de agua «SFS» en una esquina. Si la
marca aparece más en una clase que en otra, el modelo podría aprender la marca en lugar de la lesión. Casi todo el
conjunto viene de una sola fuente ({fuentes}), así que comparar por fuente no basta: conviene contar la marca por
clase antes de entrenar o recortar el borde inferior de las imágenes.
"""
    texto = FICHA.read_text(encoding="utf-8")
    if MARCA_FICHA in texto:
        texto = texto[:texto.index(MARCA_FICHA)].rstrip() + "\n"
    FICHA.write_text(texto + "\n" + seccion, encoding="utf-8")


if __name__ == "__main__":
    main()
