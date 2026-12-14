"""Briefing, pasos 5–6: conjunto de 5 clases y pliegues para la validación cruzada.

1. Toma `datos_derivados/cortes_selfclean.csv` (salida de 08):
     incluida                       -> dentro
     revisar + decisión "ok"        -> dentro   (revision/revision_selfclean.csv, exportado de la galería)
     revisar + "excluir"/"incierto" -> fuera
     revisar sin decisión           -> fuera    (se avisa: la revisión está incompleta)
     excluida_off_topic             -> fuera
   Si una copia se excluyó por un problema de la imagen, se excluyen también sus casi-duplicados.
2. Fusiona pseudoporfiria con PCT en la clase `PCT_pseudoporfiria` (no se distinguen por imagen; briefing 3.2).
3. Agrupa los casi-duplicados: CleanPatrick, pares de SelfClean con distancia <= UMBRAL_SELFCLEAN y los pares
   vistos a mano en la revisión (revision/duplicados_manual.csv).
4. Asigna a cada imagen un pliegue de 0 a 4 (StratifiedGroupKFold, estratificado por clase y agrupado por
   duplicados), de modo que una foto y sus copias nunca queden en dos pliegues. Decisión del 5-12-2026: validación
   cruzada de 5 pliegues en lugar de la partición fija 70/15/15, para probar las hipótesis con todas las imágenes.
   En cada vuelta k, el pliegue k es la prueba, el (k+1) mod 5 la validación y los otros 3 el entrenamiento
   (scripts/colab/pct_colab.py, asignar_split).

Uso: .venv/Scripts/python scripts/09_conjunto_5clases.py
Salidas: datos_derivados/conjunto_5clases_v2.csv (v1 = partición fija del 14-11, historial) y una sección en FICHA_DATOS.md
"""
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from comun import DERIVADOS, FICHA, IMAGENES, REVISION, UnionFind, buscar_imagen

CORTES = DERIVADOS / "cortes_selfclean.csv"
REVISION_SC = REVISION / "revision_selfclean.csv"
SELFCLEAN_DUP = DERIVADOS / "selfclean" / "selfclean_duplicados.csv"
DUP_MANUAL = REVISION / "duplicados_manual.csv"
SALIDA = DERIVADOS / "conjunto_5clases_v2.csv"
UMBRAL_SELFCLEAN = 0.01
SEMILLA = 42
N_PLIEGUES = 5
FUSION = {"pseudoporfiria": "PCT_pseudoporfiria", "PCT": "PCT_pseudoporfiria"}
CLASES = ["PCT_pseudoporfiria", "fotodermatosis", "liquen_plano", "epidermolisis_ampollosa", "penfigoide_gestacional"]
PROPAGABLES = {"no_es_piel", "collage", "texto_o_marca_de_agua", "lesion_no_visible", "mala_calidad"}
MARCA_FICHA = "<!-- conjunto_5clases -->"


def leer_revision() -> pd.DataFrame:
    if not REVISION_SC.exists():
        return pd.DataFrame(columns=["md5hash", "decision", "motivo_exclusion"])
    rv = pd.read_csv(REVISION_SC, dtype=str, encoding="utf-8-sig").fillna("")
    rv["decision"] = rv.decision.str.strip().str.lower()
    malas = set(rv.decision) - {"", "ok", "excluir", "incierto"}
    assert not malas, f"decisiones no válidas en {REVISION_SC.name}: {malas}"
    return rv[["md5hash", "decision", "motivo_exclusion"]]


def grupos_duplicados(df: pd.DataFrame) -> pd.Series:
    uf = UnionFind()
    for m, g in zip(df.md5hash, df.grupo_duplicados):
        uf.unir(f"img:{m}", f"cp:{int(g)}" if pd.notna(g) else f"img:{m}")
    presentes = set(df.md5hash)
    pares = pd.read_csv(SELFCLEAN_DUP)
    pares = pares[(pares.score <= UMBRAL_SELFCLEAN) & pares.md5hash_a.isin(presentes) & pares.md5hash_b.isin(presentes)]
    for a, b in zip(pares.md5hash_a, pares.md5hash_b):
        uf.unir(f"img:{a}", f"img:{b}")
    if DUP_MANUAL.exists():
        manual = pd.read_csv(DUP_MANUAL, encoding="utf-8-sig")
        for a, b in zip(manual.md5hash_a, manual.md5hash_b):
            if a in presentes and b in presentes:
                uf.unir(f"img:{a}", f"img:{b}")
    raiz = df.md5hash.map(lambda m: uf.buscar(f"img:{m}"))
    ids = {r: i for i, r in enumerate(sorted(set(raiz)))}
    return raiz.map(ids)


def main():
    cortes = pd.read_csv(CORTES)
    rv = leer_revision()
    df = cortes.merge(rv, on="md5hash", how="left")
    df["decision"] = df.decision.fillna("")
    df["motivo_exclusion"] = df.motivo_exclusion.fillna("")

    revisar = df.estado_selfclean == "revisar"
    pendientes = int((revisar & (df.decision == "")).sum())
    df["final_5c"] = "fuera"
    df.loc[df.estado_selfclean == "incluida", "final_5c"] = "dentro"
    df.loc[revisar & (df.decision == "ok"), "final_5c"] = "dentro"

    # Propagar exclusiones por problema de imagen dentro de cada grupo de duplicados.
    df["grupo_final"] = grupos_duplicados(df)
    malos = set(df.loc[df.motivo_exclusion.isin(PROPAGABLES), "grupo_final"])
    propagadas = int(((df.final_5c == "dentro") & df.grupo_final.isin(malos)).sum())
    df.loc[df.grupo_final.isin(malos), "final_5c"] = "fuera"

    out = df[df.final_5c == "dentro"].copy()
    out["clase"] = out.clase_estudio.map(lambda c: FUSION.get(c, c))
    assert set(out.clase) <= set(CLASES), set(out.clase) - set(CLASES)

    # Pliegues para la validación cruzada, agrupados por duplicados.
    sgkf = StratifiedGroupKFold(n_splits=N_PLIEGUES, shuffle=True, random_state=SEMILLA)
    out["pliegue"] = -1
    for k, (_, idx) in enumerate(sgkf.split(out, out.clase, groups=out.grupo_final)):
        out.iloc[idx, out.columns.get_loc("pliegue")] = k
    assert (out.pliegue >= 0).all()
    assert (out.groupby("grupo_final").pliegue.nunique() == 1).all(), "un grupo de duplicados quedó en dos pliegues"
    assert (pd.crosstab(out.clase, out.pliegue) > 0).all().all(), "algún pliegue se quedó sin una clase"

    out["archivo"] = [str(p.relative_to(IMAGENES)) if (p := buscar_imagen(m)) else "" for m in out.md5hash]
    sin_archivo = int((out.archivo == "").sum())
    cols = ["md5hash", "archivo", "clase", "clase_estudio", "pliegue", "grupo_final", "fitzpatrick_scale",
            "estado_selfclean", "decision"]
    out = out[cols].sort_values(["pliegue", "clase", "md5hash"])
    out.to_csv(SALIDA, index=False)

    tabla = pd.crosstab(out.clase, out.pliegue, margins=True, margins_name="total")
    fst = pd.crosstab(out.clase, out.fitzpatrick_scale.map(
        lambda x: "desc." if x == -1 else "I-II" if x <= 2 else "III-IV" if x <= 4 else "V-VI"))
    escribir_ficha(out, tabla, fst, df, pendientes, propagadas)

    if pendientes:
        print(f"AVISO: {pendientes} imágenes a revisar siguen sin decisión y quedan FUERA. "
              f"Termina la revisión (revision/INSTRUCCIONES_SELFCLEAN.md) y vuelve a correr este script.")
    print(f"Conjunto: {len(out)} imágenes; exclusiones propagadas por duplicados: {propagadas}; sin archivo: {sin_archivo}")
    print(tabla.to_string())
    print(f"Guardado en {SALIDA}")


def tabla_md(t: pd.DataFrame) -> str:
    t = t.reset_index()
    filas = ["| " + " | ".join(map(str, t.columns)) + " |", "|" + "---|" * len(t.columns)]
    filas += ["| " + " | ".join(map(str, r)) + " |" for r in t.itertuples(index=False)]
    return "\n".join(filas)


def escribir_ficha(out, tabla, fst, df, pendientes, propagadas):
    estado = (f"**Revisión manual incompleta: {pendientes} imágenes sin decisión (quedan fuera).**"
              if pendientes else ("Revisión completa. La hizo un asistente de IA (Claude) el 5-12-2026, antes de entrenar y sin ver "
                  "predicciones. Juzgó solo la validez de la imagen, no el diagnóstico: se conserva la etiqueta de "
                  "Fitzpatrick17k. Las imágenes que marcan las dos fuentes quedaron fuera sin revisar."))
    rev = df[df.estado_selfclean == "revisar"].decision.replace("", "sin decisión").value_counts()
    seccion = f"""{MARCA_FICHA}
## Conjunto de 5 clases (v2, 5-12-2026)

Generado con `scripts/08_cortes_selfclean.py` y `scripts/09_conjunto_5clases.py` → `datos_derivados/conjunto_5clases_v2.csv`.
{estado}

### Limpieza (ambas fuentes)
- Base: {len(df)} imágenes con las que se corrió SelfClean (las no excluidas por las reglas de CleanPatrick y del atlas).
- Fuera de tema: {int(df.sc_off_topic.sum())} quitadas automáticamente (score off-topic de SelfClean < 0,87, según el briefing).
  Nota: en la revisión del conjunto binario, el top 12 de off-topic eran casi todas imágenes válidas; el corte sigue
  el briefing, pero conviene mencionarlo como limitación.
- Revisión manual: {int((df.estado_selfclean == 'revisar').sum())} imágenes marcadas por las reglas/CleanPatrick o por el
  ranking de error de etiqueta de SelfClean (< 0,34). Decisiones: {", ".join(f"{k} {v}" for k, v in rev.items())}.
- Exclusiones propagadas a casi-duplicados: {propagadas}.
- Pseudoporfiria se fusiona con PCT (`PCT_pseudoporfiria`).

### Pliegues de la validación cruzada (estratificados y agrupados por duplicados, semilla {SEMILLA})
{tabla_md(tabla)}

Fitzpatrick17k no trae identificador de paciente. Los grupos de duplicados juntan copias y recortes de una misma
foto, pero dos fotos distintas del mismo paciente pueden caer en pliegues distintos. Esto afecta por igual a los dos
modelos que se comparan, y se declara como amenaza a la validez interna.

### Fototipo (descriptivo; FST de Fitzpatrick 17k)
{tabla_md(fst)}
"""
    texto = FICHA.read_text(encoding="utf-8")
    if MARCA_FICHA in texto:
        inicio = texto.index(MARCA_FICHA)
        siguiente = texto.find("<!-- ", inicio + len(MARCA_FICHA))
        resto = texto[siguiente:] if siguiente != -1 else ""
        texto = texto[:inicio].rstrip() + "\n" + ("\n" + resto if resto else "")
    FICHA.write_text(texto.rstrip() + "\n\n" + seccion, encoding="utf-8")


if __name__ == "__main__":
    main()
