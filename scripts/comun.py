"""Rutas compartidas por todos los scripts del etiquetado."""
import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent

# Se puede apuntar a otra carpeta con la variable de entorno FITZ_IMAGENES.
IMAGENES = Path(os.environ.get("FITZ_IMAGENES", RAIZ / "imagenes"))
REPO = RAIZ / "fitzpatrick17k"
F17K_CSV = REPO / "fitzpatrick17k.csv"
CSCW = REPO / "annotation_evaluation" / "data"
CLEANPATRICK = RAIZ / "datos_externos" / "cleanpatrick"

DERIVADOS = RAIZ / "datos_derivados"
REVISION = RAIZ / "revision"

TABLA_MAESTRA = DERIVADOS / "tabla_maestra.csv"
MAPA_CLASES = DERIVADOS / "mapa_clases.csv"
ESTADO_REGLAS = DERIVADOS / "estado_reglas.csv"
INVENTARIO = DERIVADOS / "inventario_imagenes.csv"
REVISION_CSV = REVISION / "revision.csv"
ETIQUETAS_FINALES = DERIVADOS / "etiquetas_estudio_v1.csv"
FICHA = DERIVADOS / "FICHA_DATOS.md"

EXTENSIONES = (".jpg", ".jpeg", ".png")


def subcarpeta_url(url: str) -> str:
    """Diagnóstico original del atlas, tomado de la ruta de la URL.

    DermaAmin guarda cada foto en una carpeta con el nombre de la enfermedad
    (…/clinical-pic/p/porphyria-cutanea-tarda/foto1.jpg). Atlas Dermatológico
    solo usa un identificador numérico, así que no aporta subtipo.
    """
    if not url:
        return "SIN_URL"
    if "dermaamin" in url:
        return url.rstrip("/").split("/")[-2]
    return "ATLAS_SIN_SUBTIPO"


def fuente(url: str) -> str:
    if "dermaamin" in url:
        return "dermaamin"
    if "atlasdermatologico" in url:
        return "atlasdermatologico"
    return "desconocida"


_INDICE = None


def indice_imagenes() -> dict:
    """md5hash -> ruta, buscando en imagenes/ y sus subcarpetas.

    Acepta archivos con extensión de imagen o sin extensión (train.py del repo
    abre las imágenes usando solo el md5hash como nombre).
    """
    global _INDICE
    if _INDICE is None:
        _INDICE = {}
        for p in IMAGENES.rglob("*"):
            if p.is_file() and (p.suffix.lower() in EXTENSIONES or p.suffix == ""):
                _INDICE.setdefault(p.stem.lower(), p)
    return _INDICE


def buscar_imagen(md5hash: str):
    """Devuelve la ruta de la imagen de un md5hash, o None si no está."""
    return indice_imagenes().get(md5hash.lower())


class UnionFind:
    """Une grupos de casi-duplicados de forma transitiva (si A~B y B~C, A, B y C van juntos)."""

    def __init__(self):
        self.padre = {}

    def buscar(self, a):
        self.padre.setdefault(a, a)
        while self.padre[a] != a:
            self.padre[a] = self.padre[self.padre[a]]
            a = self.padre[a]
        return a

    def unir(self, a, b):
        self.padre[self.buscar(a)] = self.buscar(b)
