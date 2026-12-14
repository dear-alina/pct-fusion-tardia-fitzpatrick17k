"""Arma el paquete que se sube a Google Drive para entrenar en Colab (se puede llevar a otra laptop).

Contenido de `paquete_colab_5clases.zip`:
  INSTRUCCIONES.md          (pasos y tiempos para correr el entrenamiento en otra computadora)
  cuadernos/10_vgg16_baseline.ipynb, 11_fusion_tardia.ipynb, 12_evaluacion.ipynb
  conjunto_5clases_v2.csv   (salida de 09, con los 5 pliegues)
  imagenes/<archivo>        (solo las imágenes del conjunto, recortadas; ver abajo)
  pct_colab.py              (código compartido por los cuadernos 10–12)
  piel_sana_v1.csv + piel_sana/<archivo>   (si existe la salida de 11: prueba fuera de clase, no se entrena)

Recorte de la marca «SFS»: la marca de agua aparece abajo a la izquierda en 66 imágenes, casi todas de liquen plano
y ninguna de PCT (scripts/12_confusion.py). Es un atajo que el modelo podría aprender (sem07 diap. 21–23). Para
quitarla sin favorecer a ninguna clase, se recorta el mismo 15 % inferior de TODAS las imágenes, incluida la piel
sana. La marca siempre empieza por debajo del 86,8 % de la altura.

Uso: .venv/Scripts/python scripts/10_paquete_colab.py
"""
import io
import zipfile

import pandas as pd
from PIL import Image

from comun import DERIVADOS, IMAGENES, RAIZ

CONJUNTO = DERIVADOS / "conjunto_5clases_v2.csv"
PIEL_SANA = DERIVADOS / "piel_sana_v1.csv"
COLAB = RAIZ / "scripts" / "colab"
CODIGO = COLAB / "pct_colab.py"
CUADERNOS = ["10_vgg16_baseline.ipynb", "11_fusion_tardia.ipynb", "12_evaluacion.ipynb"]
INSTRUCCIONES = COLAB / "INSTRUCCIONES_ENTRENAMIENTO.md"
SALIDA = RAIZ / "paquete_colab_5clases.zip"
RECORTE_INFERIOR = 0.15


def recortada(ruta) -> bytes:
    """La imagen sin el 15 % inferior, en el mismo formato."""
    with Image.open(ruta) as im:
        formato = im.format or "JPEG"
        im = im.convert("RGB")
        ancho, alto = im.size
        im = im.crop((0, 0, ancho, round(alto * (1 - RECORTE_INFERIOR))))
        buf = io.BytesIO()
        im.save(buf, format=formato, **({"quality": 95} if formato == "JPEG" else {}))
        return buf.getvalue()


def main():
    df = pd.read_csv(CONJUNTO)
    assert (df.archivo.notna() & (df.archivo != "")).all(), "hay imágenes sin archivo: corre 09 de nuevo"
    with zipfile.ZipFile(SALIDA, "w", zipfile.ZIP_STORED) as z:  # JPG ya comprimidos
        z.write(INSTRUCCIONES, "INSTRUCCIONES.md")
        for c in CUADERNOS:
            z.write(COLAB / c, f"cuadernos/{c}")
        z.write(CONJUNTO, CONJUNTO.name)
        z.write(CODIGO, "pct_colab.py")
        for a in df.archivo:
            z.writestr(f"imagenes/{a}", recortada(IMAGENES / a))
        if PIEL_SANA.exists():
            sana = pd.read_csv(PIEL_SANA)
            z.write(PIEL_SANA, "piel_sana_v1.csv")
            for a, r in zip(sana.archivo, sana.ruta):
                z.writestr(f"piel_sana/{a}", recortada(RAIZ / r))
            print(f"piel sana: {len(sana)} imágenes (fuera de clase)")
    print(f"{SALIDA} · {len(df)} imágenes (sin el {RECORTE_INFERIOR:.0%} inferior) · "
          f"{SALIDA.stat().st_size / 1e6:.1f} MB")
    print(df.groupby(["clase", "pliegue"]).size().unstack().to_string())


if __name__ == "__main__":
    main()
