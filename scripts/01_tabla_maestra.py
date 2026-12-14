"""Fase 1, paso 1: une todas las fuentes de etiquetas en una sola tabla por md5hash.

Fuentes:
  - fitzpatrick17k.csv (enfermedad, fototipo Scale y Centaur, qc, url)
  - CleanPatrick: off-topic, error de etiqueta (+ probabilidad) y grupo de casi-duplicados
  - Paper CSCW: reportes de anotadores (x_scaling_flags.csv) y fototipo de 3 dermatólogos (x_holdout_r140.csv)

Uso: .venv/Scripts/python scripts/01_tabla_maestra.py
Salida: datos_derivados/tabla_maestra.csv
"""
import pandas as pd

from comun import F17K_CSV, CSCW, CLEANPATRICK, TABLA_MAESTRA, DERIVADOS, subcarpeta_url, fuente


def sin_extension(s: pd.Series) -> pd.Series:
    return s.astype(str).str.replace(r"\.jpg$", "", regex=True)


def main():
    df = pd.read_csv(F17K_CSV)
    df["url"] = df["url"].fillna("")
    df["fuente"] = df["url"].map(fuente)
    df["subcarpeta_url"] = df["url"].map(subcarpeta_url)

    # Fototipo: Scale es la etiqueta "oficial"; Centaur es la segunda opinión.
    s, c = df["fitzpatrick_scale"], df["fitzpatrick_centaur"]
    df["fst_concordante"] = ((s > 0) & (c > 0) & ((s - c).abs() <= 1)).astype(int)
    df["fst_discordancia_mayor_1"] = ((s > 0) & (c > 0) & ((s - c).abs() > 1)).astype(int)

    # CleanPatrick
    cp = pd.read_csv(CLEANPATRICK / "combined_annotations.csv")[
        ["md5hash", "off_topic_sample", "label_error", "nd_clique"]]
    cp = cp.rename(columns={"off_topic_sample": "cp_off_topic", "label_error": "cp_label_error",
                            "nd_clique": "grupo_duplicados"})
    le_meta = pd.read_csv(CLEANPATRICK / "label_errors_meta.csv")[["md5hash", "proba"]]
    le_meta = le_meta.rename(columns={"proba": "cp_label_error_proba"})
    df = df.merge(cp, on="md5hash", how="left").merge(le_meta, on="md5hash", how="left")
    df["en_cleanpatrick"] = df["cp_off_topic"].notna().astype(int)
    tam = df.groupby("grupo_duplicados")["md5hash"].transform("size")
    df["tamano_grupo_duplicados"] = tam.where(df["en_cleanpatrick"] == 1)

    # Reportes de anotadores (paper CSCW): una fila por imagen, con todos sus motivos.
    fl = pd.read_csv(CSCW / "x_scaling_flags.csv")
    fl["md5hash"] = sin_extension(fl["hasher"])
    fl["message"] = fl["message"].fillna("").astype(str)
    agg = fl.groupby("md5hash").agg(
        reporte_motivos=("reason", lambda x: "|".join(sorted(set(x)))),
        reporte_mensajes=("message", lambda x: " || ".join(m for m in x if m)[:500]),
    ).reset_index()
    agg["reporte_irrelevante"] = agg["reporte_motivos"].str.contains("inappropriate|irrelevant").astype(int)
    df = df.merge(agg, on="md5hash", how="left")

    # Fototipo de 3 dermatólogos (solo 140 imágenes). -1 = no aplica.
    ho = pd.read_csv(CSCW / "x_holdout_r140.csv")
    ho["md5hash"] = sin_extension(ho["hasher"])
    ex = ho[["e_1_label", "e_2_label", "e_3_label"]]

    def mayoria(fila):
        vc = fila.value_counts()
        return vc.index[0] if vc.iloc[0] >= 2 else pd.NA

    ho["fst_expertos_mayoria"] = ex.apply(mayoria, axis=1)
    ho = ho.rename(columns={"e_1_label": "fst_experto1", "e_2_label": "fst_experto2", "e_3_label": "fst_experto3"})
    df = df.merge(ho[["md5hash", "fst_experto1", "fst_experto2", "fst_experto3", "fst_expertos_mayoria"]],
                  on="md5hash", how="left")

    DERIVADOS.mkdir(exist_ok=True)
    df.to_csv(TABLA_MAESTRA, index=False)

    print(f"Filas: {len(df)} (únicas: {df.md5hash.nunique()})")
    print(f"En CleanPatrick: {df.en_cleanpatrick.sum()}")
    print(f"CleanPatrick off-topic: {int(df.cp_off_topic.sum())}, error de etiqueta: {int(df.cp_label_error.sum())}, "
          f"grupos de duplicados: {df.grupo_duplicados.nunique()}")
    print(f"Imágenes con reporte CSCW: {df.reporte_motivos.notna().sum()} "
          f"(irrelevante/inapropiada: {int(df.reporte_irrelevante.fillna(0).sum())})")
    print(f"Con fototipo experto: {df.fst_experto1.notna().sum()}")
    print(f"Fototipo discordante (>1): {df.fst_discordancia_mayor_1.sum()}")
    print(f"Guardado en {TABLA_MAESTRA}")


if __name__ == "__main__":
    main()
