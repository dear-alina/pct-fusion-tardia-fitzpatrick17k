"""Conjunto de piel sana para la prueba fuera de clase (no se entrena con él).

Fuente: 11k Hands (Afifi, 2019), «free for reasonable academic fair use». Ver avance/04_dataset_piel_sana.md.
Antes de correrlo, deja en datos_externos/11k_hands/:
  HandInfo.csv   https://drive.google.com/file/d/1RC86-rVOR8c93XAfM9b9R45L7C2B0FdA
  Hands.zip      https://drive.google.com/open?id=1KcMYcNJgtK1zZvfl_9sTqnyBUTri2aP2  (632 MB)

Selección: solo dorso de la mano, sin accesorios, esmalte ni irregularidades, y N imágenes por persona
(por defecto 1, al azar con semilla fija) para no inflar el n con fotos casi iguales de la misma mano.

El color de piel de 11k Hands (very fair / fair / medium / dark) es una etiqueta visual del autor,
no un fototipo Fitzpatrick. La correspondencia con los grupos I-II / III-IV / V-VI es APROXIMADA.

Revisión visual: las imágenes listadas en revision/exclusion_piel_sana.csv (esmalte, accesorios, marcas en la
piel, foto movida) se quitan DESPUÉS de elegir una por persona, para no cambiarlas por otra sin revisar.

Salida: datos_derivados/piel_sana_v1.csv, las imágenes en datos_externos/11k_hands/imagenes/ y una sección
en FICHA_DATOS.md (se reemplaza si ya existe; si corres 05 o 06, vuelve a correr este script).
Uso: .venv/Scripts/python -I scripts/11_piel_sana.py [--por-persona N]
"""
import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
CARPETA = RAIZ / "datos_externos" / "11k_hands"
INFO = CARPETA / "HandInfo.csv"
ZIP = CARPETA / "Hands.zip"
IMAGENES = CARPETA / "imagenes"
DERIVADOS = RAIZ / "datos_derivados"
SALIDA = DERIVADOS / "piel_sana_v1.csv"
CONJUNTO = DERIVADOS / "conjunto_5clases_v2.csv"
EXCLUSION = RAIZ / "revision" / "exclusion_piel_sana.csv"
FICHA = DERIVADOS / "FICHA_DATOS.md"
MARCA_FICHA = "<!-- piel_sana -->"
SEMILLA = 42

# Aproximación: valor Fitzpatrick representativo de cada categoría visual de 11k Hands.
FOTOTIPO_APROX = {"very fair": 1, "fair": 2, "medium": 4, "dark": 6}


def grupo(f: int) -> str:
    return "I-II" if f <= 2 else "III-IV" if f <= 4 else "V-VI"


def seleccionar(info: pd.DataFrame, por_persona: int) -> pd.DataFrame:
    d = info[info.aspectOfHand.str.startswith("dorsal")
             & (info.accessories == 0) & (info.nailPolish == 0) & (info.irregularities == 0)]
    desconocidos = set(d.skinColor) - set(FOTOTIPO_APROX)
    assert not desconocidos, f"colores de piel no previstos: {desconocidos}"
    d = d.sample(frac=1, random_state=SEMILLA).groupby("id", sort=True).head(por_persona)
    return d.sort_values(["id", "imageName"]).reset_index(drop=True)


def extraer(nombres: set[str]) -> dict[str, Path]:
    """Extrae solo las imágenes elegidas. Usa el nombre base para no escribir fuera de IMAGENES."""
    IMAGENES.mkdir(parents=True, exist_ok=True)
    rutas = {}
    with zipfile.ZipFile(ZIP) as z:
        for miembro in z.infolist():
            base = Path(miembro.filename).name
            if base in nombres and not miembro.is_dir():
                destino = IMAGENES / base
                if not destino.exists():
                    destino.write_bytes(z.read(miembro))
                rutas[base] = destino
    return rutas


def md5(ruta: Path) -> str:
    return hashlib.md5(ruta.read_bytes()).hexdigest()


def escribir_ficha(out: pd.DataFrame, por_persona: int, excluidas: int = 0):
    tabla = out.groupby(["grupo_fototipo", "color_piel_original"]).agg(
        imagenes=("archivo", "size"), personas=("id_persona", "nunique")).reset_index()
    filas = "\n".join(f"| {r.grupo_fototipo} | {r.color_piel_original} | {r.personas} | {r.imagenes} |"
                      for r in tabla.itertuples())
    seccion = f"""{MARCA_FICHA}
## Piel sana: prueba fuera de clase (v1)

Generado con `scripts/11_piel_sana.py` → `datos_derivados/piel_sana_v1.csv`. Ver `avance/04_dataset_piel_sana.md`.

- Fuente: 11k Hands (Afifi, 2019), «free for reasonable academic fair use». **No se entrena con estas imágenes.**
- Dorso de la mano, sin accesorios, esmalte ni irregularidades; {por_persona} imagen(es) por persona (semilla {SEMILLA}).
- {len(out)} imágenes de {out.id_persona.nunique()} personas. Ningún md5 coincide con el conjunto de 5 clases.
- Revisión visual del 5-12-2026 (asistente de IA, Claude): {excluidas} imágenes excluidas por esmalte, accesorios,
  marcas en la piel o foto movida (`revision/exclusion_piel_sana.csv`).
- El fototipo es **aproximado** desde el color de piel visual de 11k Hands (very fair→I, fair→II, medium→IV,
  dark→VI). No es un FST medido.
- No hay piel latinoamericana ni andina: no existe un dataset público de piel sana con esa población.

| Grupo | Color de piel (11k Hands) | Personas | Imágenes |
|---|---|---|---|
{filas}
"""
    texto = FICHA.read_text(encoding="utf-8")
    if MARCA_FICHA in texto:
        inicio = texto.index(MARCA_FICHA)
        siguiente = texto.find("<!-- ", inicio + len(MARCA_FICHA))
        resto = texto[siguiente:] if siguiente != -1 else ""
        texto = texto[:inicio].rstrip() + "\n" + ("\n" + resto if resto else "")
    FICHA.write_text(texto.rstrip() + "\n\n" + seccion, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--por-persona", type=int, default=1)
    args = ap.parse_args()
    for f in (INFO, ZIP):
        if not f.exists():
            sys.exit(f"Falta {f}. Ver el docstring para descargarlo.")

    info = pd.read_csv(INFO, dtype={"id": str})
    sel = seleccionar(info, args.por_persona)
    excluidas = 0
    if EXCLUSION.exists():
        fuera = set(pd.read_csv(EXCLUSION, encoding="utf-8-sig").archivo)
        excluidas = int(sel.imageName.isin(fuera).sum())
        sel = sel[~sel.imageName.isin(fuera)].reset_index(drop=True)
    rutas = extraer(set(sel.imageName))
    faltan = set(sel.imageName) - set(rutas)
    assert not faltan, f"{len(faltan)} imágenes no están en el zip (ej. {sorted(faltan)[:2]})"

    out = pd.DataFrame({
        "md5hash": [md5(rutas[n]) for n in sel.imageName],
        "archivo": sel.imageName,
        "ruta": [str(rutas[n].relative_to(RAIZ)).replace("\\", "/") for n in sel.imageName],
        "fuente": "11k_hands",
        "id_persona": sel.id,
        "edad": sel.age,
        "sexo": sel.gender,
        "mano": sel.aspectOfHand,
        "color_piel_original": sel.skinColor,
        "fitzpatrick_scale": sel.skinColor.map(FOTOTIPO_APROX),
    })
    out["grupo_fototipo"] = out.fitzpatrick_scale.map(grupo)

    if CONJUNTO.exists():
        cruce = set(out.md5hash) & set(pd.read_csv(CONJUNTO).md5hash)
        assert not cruce, f"{len(cruce)} imágenes de piel sana están en el conjunto de 5 clases"
    assert out.md5hash.is_unique, "hay imágenes repetidas byte a byte"

    out.to_csv(SALIDA, index=False)
    if FICHA.exists():
        escribir_ficha(out, args.por_persona, excluidas)
    print(f"{SALIDA} · {len(out)} imágenes · {out.id_persona.nunique()} personas")
    print(out.groupby(["grupo_fototipo", "color_piel_original"]).agg(
        imagenes=("archivo", "size"), personas=("id_persona", "nunique")).to_string())


if __name__ == "__main__":
    main()
