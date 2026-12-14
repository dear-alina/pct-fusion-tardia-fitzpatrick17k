"""Fase 1, paso 3: asigna a cada imagen del estudio un estado y una clase.

Estados:
  incluida  -> pasa todas las reglas (puede llevar `avisos` informativos)
  excluida  -> motivo en `motivo`
  revisar   -> necesita que una persona la mire (motivos en `motivo`)

Acciones del mapa:
  incluir            -> la subcarpeta del atlas confirma la clase
  incluir_si_limpia  -> sin subtipo (Atlas Dermatológico); cualquier marca de CleanPatrick manda a revisar
  revisar            -> siempre la mira una persona
  excluir            -> la subcarpeta contradice la clase

El fototipo discordante es solo un aviso: no cambia la clase de enfermedad.

El mapa label + subcarpeta_url -> clase está en datos_derivados/mapa_clases.csv (editable).
Las imágenes que no aparecen en el mapa no forman parte del estudio.

Uso: .venv/Scripts/python scripts/02_reglas.py
Salida: datos_derivados/estado_reglas.csv (solo imágenes del estudio)
"""
import pandas as pd

from comun import TABLA_MAESTRA, MAPA_CLASES, ESTADO_REGLAS

UMBRAL_ERROR_ETIQUETA = 0.77  # el que usó CleanPatrick para su etiqueta binaria
UMBRAL_ERROR_FUERTE = 0.95    # coincide con el 22 % de errores del paper de CleanPatrick


def evaluar(fila) -> tuple[str, str, str]:
    excluir, revisar, avisos = [], [], []

    if fila.accion == "excluir":
        excluir.append(f"subcarpeta_incompatible({fila.subcarpeta_url})")
    if fila.cp_off_topic == 1:
        excluir.append("cleanpatrick_off_topic")
    if fila.reporte_irrelevante == 1:
        excluir.append("reporte_irrelevante_cscw")
    if str(fila.qc).startswith("3"):
        excluir.append("qc_dermatologo_mal_etiquetada")
    if excluir:
        return "excluida", ";".join(excluir), ""

    if fila.accion == "revisar":
        revisar.append("subtipo_no_confirmado" if fila.subcarpeta_url == "ATLAS_SIN_SUBTIPO"
                       else f"posible_reasignacion({fila.subcarpeta_url})")

    # Error de etiqueta según CleanPatrick. Si la subcarpeta del atlas confirma el diagnóstico
    # (accion = incluir), un error moderado solo queda como aviso: el voto de personal no
    # dermatólogo pesa menos que el diagnóstico del atlas y marca más la piel muy oscura.
    proba = fila.cp_label_error_proba
    if pd.notna(proba) and proba >= UMBRAL_ERROR_ETIQUETA:
        fuerte = proba >= UMBRAL_ERROR_FUERTE
        texto = f"cleanpatrick_error_etiqueta_{'fuerte' if fuerte else 'moderado'}({proba:.2f})"
        if fuerte or fila.accion != "incluir":
            revisar.append(texto)
        else:
            avisos.append(texto)
    if fila.en_cleanpatrick == 0:
        revisar.append("sin_anotacion_cleanpatrick")
    if pd.notna(fila.reporte_motivos):
        revisar.append(f"reporte_cscw({fila.reporte_motivos})")
    if str(fila.qc).startswith("5"):
        revisar.append("qc_dermatologo_dudosa")
    if fila.fst_discordancia_mayor_1 == 1:
        avisos.append("fototipo_discordante")

    if revisar:
        return "revisar", ";".join(revisar), ";".join(avisos)
    return "incluida", "", ";".join(avisos)


def main():
    tm = pd.read_csv(TABLA_MAESTRA)
    mapa = pd.read_csv(MAPA_CLASES, dtype=str).fillna("")
    validas = {"incluir", "excluir", "revisar", "incluir_si_limpia"}
    malas = set(mapa.accion) - validas
    if malas:
        raise SystemExit(f"Acciones no válidas en mapa_clases.csv: {malas}")
    if mapa.duplicated(["label", "subcarpeta_url"]).any():
        raise SystemExit("Hay filas repetidas (label + subcarpeta_url) en mapa_clases.csv")

    est = tm.merge(mapa, on=["label", "subcarpeta_url"], how="inner")

    # Subcarpetas de labels del estudio que el mapa no cubre: avisar en vez de ignorarlas en silencio.
    labels_estudio = set(mapa.label)
    cubiertas = set(zip(mapa.label, mapa.subcarpeta_url))
    sin_mapa = tm[tm.label.isin(labels_estudio) & tm.label.ne("drug eruption")]
    sin_mapa = sin_mapa[[(l, s) not in cubiertas for l, s in zip(sin_mapa.label, sin_mapa.subcarpeta_url)]]
    if len(sin_mapa):
        print("AVISO: subcarpetas sin regla en mapa_clases.csv:")
        print(sin_mapa.groupby(["label", "subcarpeta_url"]).size().to_string())

    res = est.apply(evaluar, axis=1, result_type="expand")
    est["estado"], est["motivo"], est["avisos"] = res[0], res[1], res[2]

    cols = ["md5hash", "clase_estudio", "estado", "motivo", "avisos", "label", "subcarpeta_url", "fuente", "accion", "nota",
            "fitzpatrick_scale", "fitzpatrick_centaur", "fst_concordante", "fst_expertos_mayoria",
            "grupo_duplicados", "tamano_grupo_duplicados", "cp_label_error_proba", "reporte_mensajes", "qc", "url"]
    est = est[cols].sort_values(["clase_estudio", "estado", "md5hash"])
    est.to_csv(ESTADO_REGLAS, index=False)

    print(f"Imágenes en el estudio (antes de filtrar): {len(est)}")
    tabla = pd.crosstab(est.clase_estudio.replace("", "(sin clase)"), est.estado, margins=True, margins_name="total")
    print(tabla.to_string())
    print(f"Guardado en {ESTADO_REGLAS}")


if __name__ == "__main__":
    main()
