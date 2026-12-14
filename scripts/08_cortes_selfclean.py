"""Briefing, pasos 3–4: cortes de SelfClean y lista de revisión manual para el conjunto de 5 clases.

Limpieza con ambas fuentes (decisión de Alina, 14-11-2026):
  1. Base: las 1.011 imágenes con las que se corrió SelfClean (las no excluidas por las reglas de 02/05:
     `incluida` + `incierta` en etiquetas_estudio_v1.csv). Las excluidas por CleanPatrick o por las reglas
     siguen fuera.
  2. Fuera de tema: se quitan automáticamente las que tienen score off-topic < UMBRAL_OFF_TOPIC (briefing).
  3. Revisión manual. Entran las imágenes que quedan y que tienen al menos una marca:
       - `incierta` por las reglas (sobre todo errores de etiqueta de CleanPatrick), o
       - entre los errores de etiqueta de SelfClean con score < UMBRAL_ERROR_ETIQUETA (briefing: top ~101).
     Prioridad: 1 = la marcan ambas fuentes, 2 = solo CleanPatrick o las reglas, 3 = solo SelfClean.
  4. Lo que no se revise, o se marque como incierto, queda fuera del conjunto final (lo aplica 09).

Uso: .venv/Scripts/python scripts/08_cortes_selfclean.py
Salidas: datos_derivados/cortes_selfclean.csv  (todas las imágenes base, con sus marcas)
         revision/lista_selfclean.csv          (las que hay que revisar; la usa 04 --selfclean)
"""
import pandas as pd

from comun import DERIVADOS, ETIQUETAS_FINALES, REVISION

UMBRAL_OFF_TOPIC = 0.87
UMBRAL_ERROR_ETIQUETA = 0.34
SELFCLEAN = DERIVADOS / "selfclean"
SALIDA = DERIVADOS / "cortes_selfclean.csv"
LISTA = REVISION / "lista_selfclean.csv"


def main():
    et = pd.read_csv(ETIQUETAS_FINALES)
    base = et[et.final.isin(["incluida", "incierta"])].copy()

    off = pd.read_csv(SELFCLEAN / "selfclean_off_topic.csv").set_index("md5hash")
    err = pd.read_csv(SELFCLEAN / "selfclean_error_etiqueta.csv").set_index("md5hash")
    faltan = set(base.md5hash) - set(off.index)
    assert not faltan, f"{len(faltan)} imágenes base sin ranking de SelfClean"
    assert len(base) == len(off), f"base {len(base)} != SelfClean {len(off)}: ¿cambiaron las reglas desde la corrida?"

    base["score_off_topic"] = base.md5hash.map(off.score)
    base["score_error_etiqueta"] = base.md5hash.map(err.score)
    base["sc_off_topic"] = base.score_off_topic < UMBRAL_OFF_TOPIC
    base["sc_error_etiqueta"] = base.score_error_etiqueta < UMBRAL_ERROR_ETIQUETA
    base["marca_reglas"] = base.final == "incierta"

    quedan = ~base.sc_off_topic
    revisar = quedan & (base.marca_reglas | base.sc_error_etiqueta)
    base["estado_selfclean"] = "incluida"
    base.loc[base.sc_off_topic, "estado_selfclean"] = "excluida_off_topic"
    base.loc[revisar, "estado_selfclean"] = "revisar"
    base["prioridad"] = pd.NA
    base.loc[revisar & base.marca_reglas & base.sc_error_etiqueta, "prioridad"] = 1
    base.loc[revisar & base.marca_reglas & ~base.sc_error_etiqueta, "prioridad"] = 2
    base.loc[revisar & ~base.marca_reglas & base.sc_error_etiqueta, "prioridad"] = 3

    def motivo(f):
        partes = []
        if f.marca_reglas:
            partes.append(f"reglas/CleanPatrick: {f.motivo}")
        if f.sc_error_etiqueta:
            partes.append(f"SelfClean error de etiqueta ({f.score_error_etiqueta:.3f})")
        return " | ".join(partes)

    base["motivo_revision"] = [motivo(f) if r else "" for f, r in zip(base.itertuples(), revisar)]

    cols = ["md5hash", "clase_estudio", "final", "estado_selfclean", "prioridad", "motivo_revision",
            "score_off_topic", "score_error_etiqueta", "sc_off_topic", "sc_error_etiqueta", "marca_reglas",
            "grupo_duplicados", "fitzpatrick_scale"]
    base[cols].sort_values(["estado_selfclean", "prioridad", "clase_estudio"]).to_csv(SALIDA, index=False)
    lista = base[revisar][["md5hash", "clase_estudio", "prioridad", "motivo_revision"]]
    lista.sort_values(["prioridad", "clase_estudio"]).to_csv(LISTA, index=False)

    print(f"Base (no excluidas por reglas): {len(base)}")
    print(f"Off-topic SelfClean < {UMBRAL_OFF_TOPIC}: {int(base.sc_off_topic.sum())} fuera "
          f"({int((base.sc_off_topic & base.marca_reglas).sum())} ya estaban inciertas por las reglas)")
    print(f"Error de etiqueta SelfClean < {UMBRAL_ERROR_ETIQUETA}: {int(base.sc_error_etiqueta.sum())} "
          f"(coinciden con la marca de reglas: {int((base.sc_error_etiqueta & base.marca_reglas).sum())})")
    print(f"A revisar a mano: {len(lista)}  (prioridad 1: {int((lista.prioridad == 1).sum())}, "
          f"2: {int((lista.prioridad == 2).sum())}, 3: {int((lista.prioridad == 3).sum())})")
    print(f"Incluidas sin revisión: {int((base.estado_selfclean == 'incluida').sum())}")
    print()
    print(pd.crosstab(base.clase_estudio, base.estado_selfclean, margins=True).to_string())
    print(f"\nGuardado: {SALIDA}\nLista de revisión: {LISTA}")


if __name__ == "__main__":
    main()
