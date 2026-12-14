"""Fase 1, paso 6: junta reglas + revisión humana y produce las etiquetas finales del estudio.

Decisión final por imagen:
  - excluida por regla                     -> fuera
  - incluida por regla                     -> dentro
  - revisar + decision "ok"                -> dentro
  - revisar + decision "excluir"           -> fuera
  - revisar + decision "incierto" o vacía  -> fuera del conjunto principal (columna `final` = "incierta")

Además, la decisión se propaga dentro de cada grupo de casi-duplicados: si una copia se excluyó
por un problema de la imagen ("no_es_piel", "collage"…), todas sus copias se excluyen también.

Uso: .venv/Scripts/python scripts/05_consolidar.py
Salidas: datos_derivados/etiquetas_estudio_v1.csv y datos_derivados/FICHA_DATOS.md
"""
from datetime import date

import pandas as pd

from comun import ESTADO_REGLAS, REVISION_CSV, ETIQUETAS_FINALES, FICHA, MAPA_CLASES

PROPAGABLES = {"no_es_piel", "collage", "texto_o_marca_de_agua", "lesion_no_visible", "mala_calidad"}


def leer_revision() -> pd.DataFrame:
    if not REVISION_CSV.exists():
        return pd.DataFrame(columns=["md5hash", "decision", "motivo_exclusion", "comentario"])
    rv = pd.read_csv(REVISION_CSV, dtype=str, encoding="utf-8-sig").fillna("")
    rv["decision"] = rv["decision"].str.strip().str.lower()
    malas = set(rv["decision"]) - {"", "ok", "excluir", "incierto"}
    if malas:
        raise SystemExit(f"Valores no válidos en la columna decision de revision.csv: {malas}")
    return rv[["md5hash", "decision", "motivo_exclusion", "comentario"]]


def decidir(f) -> str:
    if f.estado == "excluida":
        return "excluida"
    if f.estado == "incluida":
        return "incluida"
    return {"ok": "incluida", "excluir": "excluida"}.get(f.decision, "incierta")


def main():
    est = pd.read_csv(ESTADO_REGLAS)
    est = est[est.clase_estudio.notna()]
    rv = leer_revision()
    df = est.merge(rv, on="md5hash", how="left")
    df[["decision", "motivo_exclusion", "comentario"]] = df[["decision", "motivo_exclusion", "comentario"]].fillna("")
    df["final"] = df.apply(decidir, axis=1)

    # Propagar exclusiones de calidad de imagen a las demás copias del mismo grupo.
    malos = df[(df.decision == "excluir") & df.motivo_exclusion.isin(PROPAGABLES)].grupo_duplicados.dropna()
    propagar = df.grupo_duplicados.isin(set(malos)) & (df.final != "excluida")
    df.loc[propagar, "final"] = "excluida"
    df.loc[propagar, "motivo_exclusion"] = "copia_de_imagen_excluida"

    # Un mismo grupo de duplicados no puede quedar en dos clases distintas dentro del conjunto final.
    dentro = df[df.final == "incluida"]
    conflictos = dentro.groupby("grupo_duplicados").clase_estudio.nunique()
    conflictos = conflictos[conflictos > 1].index
    if len(conflictos):
        df.loc[df.grupo_duplicados.isin(conflictos) & (df.final == "incluida"), "final"] = "incierta"
        df.loc[df.grupo_duplicados.isin(conflictos), "motivo_exclusion"] = "duplicados_con_clases_distintas"

    cols = ["md5hash", "clase_estudio", "final", "estado", "motivo", "avisos", "decision", "motivo_exclusion",
            "comentario", "grupo_duplicados", "fitzpatrick_scale", "fitzpatrick_centaur", "fst_concordante",
            "fst_expertos_mayoria", "label", "subcarpeta_url", "fuente", "url"]
    df = df[cols].sort_values(["clase_estudio", "final", "md5hash"])
    df.to_csv(ETIQUETAS_FINALES, index=False)
    escribir_ficha(df, rv)

    print(pd.crosstab(df.clase_estudio, df.final, margins=True, margins_name="total").to_string())
    pend = (df.estado.eq("revisar") & df.decision.eq("")).sum()
    print(f"Imágenes en revisar sin decisión todavía: {pend}")
    print(f"Guardado en {ETIQUETAS_FINALES} y {FICHA}")


def tabla_md(t: pd.DataFrame) -> str:
    t = t.reset_index()
    cab = "| " + " | ".join(map(str, t.columns)) + " |"
    sep = "|" + "---|" * len(t.columns)
    filas = ["| " + " | ".join(map(str, r)) + " |" for r in t.itertuples(index=False)]
    return "\n".join([cab, sep] + filas)


def escribir_ficha(df: pd.DataFrame, rv: pd.DataFrame):
    inc = df[df.final == "incluida"]
    fst = pd.crosstab(inc.clase_estudio, inc.fitzpatrick_scale.map(lambda x: "desc." if x == -1 else f"FST {x}"),
                      margins=True, margins_name="total")
    grupos = inc.groupby("clase_estudio").grupo_duplicados.nunique().rename("grupos únicos")
    estado = pd.crosstab(df.clase_estudio, df.final, margins=True, margins_name="total")
    motivos = (df[df.final == "excluida"].assign(m=lambda d: d.motivo.fillna("").where(d.motivo.fillna("") != "",
                                                                                    d.motivo_exclusion))
               .m.str.split(";").explode().str.replace(r"\(.*", "", regex=True).value_counts().rename("imágenes")
               .rename_axis("motivo"))
    sin_clase = (pd.read_csv(ESTADO_REGLAS).clase_estudio.isna()).sum()
    revisadas = (rv.decision != "").sum() if len(rv) else 0
    mapa = pd.read_csv(MAPA_CLASES)

    texto = f"""# Ficha de datos: PCT vs imitadores (Fitzpatrick17k)

Generada el {date.today().isoformat()} con `scripts/05_consolidar.py`. Versión de etiquetas: v1.

## Pregunta
Distinguir la porfiria cutánea tarda (PCT) de enfermedades que la imitan clínicamente (ampollas por sol o
fotosensibilidad), con liquen plano como clase control.

## Origen
- Imágenes y etiquetas: Fitzpatrick17k (Groh et al., CVPRW 2021), licencia CC BY-NC-SA 3.0.
  Fuentes originales: DermaAmin y Atlas Dermatológico.
- Calidad: CleanPatrick (Gröger et al., 2025): off-topic, error de etiqueta, grupos de casi-duplicados.
- Reportes de anotadores y fototipo experto: Groh et al., CSCW 2022.
- La clase sale de la etiqueta original **y** de la subcarpeta de la URL de DermaAmin, que guarda el diagnóstico del
  atlas (ver `datos_derivados/mapa_clases.csv`, {len(mapa)} reglas).

## Resultado por clase
{tabla_md(estado)}

`incierta` = la revisión no se ha hecho o la revisora marcó duda. No entra en el conjunto principal.

## Incluidas por fototipo (fitzpatrick_scale)
{tabla_md(fst)}

## Grupos de casi-duplicados entre las incluidas
{tabla_md(grupos.to_frame())}

Para entrenar y evaluar, dividir **por grupo de duplicados**, nunca por imagen.

## Motivos de exclusión
{tabla_md(motivos.to_frame()) if len(motivos) else "Ninguno."}

Aparte, {sin_clase} imágenes guardadas bajo estas etiquetas quedaron fuera antes de asignarles clase, porque su
subcarpeta indica otra enfermedad (p. ej. `dermatitis_artefacta`, `trauma` o `thrush` dentro de liquen plano).

## Revisión humana
- Imágenes que pasaron por revisión manual: {revisadas}.
- Criterio: solo problemas visibles (no es piel, collage, texto o marca de agua, lesión no visible, duplicado,
  mala calidad). Las dudas de diagnóstico se marcan `incierto`; no se reetiqueta.

## Limitaciones
- **Sin validación dermatológica.** Los diagnósticos vienen de los atlas; se recomienda que un dermatólogo valide al
  menos el conjunto de PCT.
- El fototipo es estimado desde la imagen por anotadores no expertos (Scale AI); Scale y Centaur coinciden
  exactamente en ~48 % de las imágenes del dataset.
- La marca de error de etiqueta de CleanPatrick es más frecuente en fototipo VI (43 % vs 30–33 %), por eso un error
  moderado en una imagen con subcarpeta confirmada solo queda como aviso.
- Clases pequeñas (PCT ~100, pseudoporfiria ~15): resultados con intervalos de confianza amplios.
- No hay piel sana ni imágenes de población andina en el dataset.
"""
    FICHA.write_text(texto, encoding="utf-8")


if __name__ == "__main__":
    main()
