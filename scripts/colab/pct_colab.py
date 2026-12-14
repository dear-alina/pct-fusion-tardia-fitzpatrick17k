"""Código compartido por los cuadernos de Colab (10 VGG-16, 11 fusión tardía, 12 evaluación).

Los cuadernos lo importan desde la carpeta del paquete en Drive. Las funciones de evaluación no necesitan
TensorFlow, para poder probarlas en local; las de entrenamiento lo importan dentro de cada función.
"""
from pathlib import Path

import numpy as np
import pandas as pd

CLASES = ["PCT_pseudoporfiria", "fotodermatosis", "liquen_plano", "epidermolisis_ampollosa", "penfigoide_gestacional"]
TAM = 224
LOTE = 32
LR = 1e-3
PACIENCIA = 10
EPOCAS_MAX = 100
DROPOUT = 0.3

# Fijados antes del experimento (sem07, guía de pruebas, principio 2.2; decisión del 4-12-2026).
# Validación cruzada de 5 pliegues (decisión del 5-12-2026): el pliegue k usa la semilla SEMILLAS_EXPERIMENTO[k].
N_PLIEGUES = 5
SEMILLAS_EXPERIMENTO = [42, 43, 44, 45, 46]   # una por pliegue: 5 ejecuciones por modelo
CAPAS_AJUSTE_FINO = 0                         # redes congeladas en todos los modelos (comparación justa)
MARGEN_H2 = 0.05                              # H2: la fusión aumenta el F1 de PCT en al menos 5 puntos
PILOTO = False                                # True = prueba rápida con 1 pliegue; sus resultados son preliminares
PLIEGUES = [0] if PILOTO else list(range(N_PLIEGUES))
VERSION_DATOS = "conjunto_5clases_v2"


# --------------------------------------------------------------------------------------------- datos
def cargar_conjunto(paquete: Path) -> pd.DataFrame:
    """Lee el conjunto del paquete (con su columna `pliegue`) y añade la ruta absoluta de cada imagen."""
    df = pd.read_csv(paquete / f"{VERSION_DATOS}.csv")
    df["ruta"] = [str(paquete / "imagenes" / a) for a in df.archivo]
    faltan = [r for r in df.ruta if not Path(r).exists()]
    assert not faltan, f"{len(faltan)} imágenes no están en el paquete (ej. {faltan[:2]})"
    assert set(df.clase) <= set(CLASES)
    assert set(df.pliegue) == set(range(N_PLIEGUES)), "el conjunto debe traer los pliegues 0 a 4"
    assert (df.groupby("grupo_final").pliegue.nunique() == 1).all(), "un grupo de duplicados está en dos pliegues"
    return df


def asignar_split(df: pd.DataFrame, pliegue: int) -> pd.DataFrame:
    """Vuelta k de la validación cruzada: el pliegue k es la prueba, el siguiente la validación (solo para la
    parada temprana) y los otros tres el entrenamiento. Cada imagen es de prueba en exactamente una vuelta."""
    val = (pliegue + 1) % N_PLIEGUES
    split = np.where(df.pliegue == pliegue, "prueba", np.where(df.pliegue == val, "validacion", "entrenamiento"))
    return df.assign(split=split)


def generadores(df: pd.DataFrame, semilla: int):
    """Entrenamiento con aumentación on-the-fly (briefing 3.4); validación y prueba sin aumentación.

    Los píxeles se entregan en 0-255: cada modelo aplica su propio preprocess_input dentro del grafo.
    """
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    aum = ImageDataGenerator(rotation_range=20, horizontal_flip=True, brightness_range=(0.85, 1.15), zoom_range=0.1)
    plano = ImageDataGenerator()
    comun = dict(x_col="ruta", y_col="clase", classes=CLASES, class_mode="categorical",
                 target_size=(TAM, TAM), batch_size=LOTE)
    tr = aum.flow_from_dataframe(df[df.split == "entrenamiento"], shuffle=True, seed=semilla, **comun)
    va = plano.flow_from_dataframe(df[df.split == "validacion"], shuffle=False, **comun)
    te = plano.flow_from_dataframe(df[df.split == "prueba"], shuffle=False, **comun)
    return tr, va, te


def pesos_clase(df: pd.DataFrame) -> dict:
    """Pesos inversos a la frecuencia en entrenamiento (complementan la aumentación con clases desbalanceadas)."""
    n = df[df.split == "entrenamiento"].clase.value_counts()
    total, k = n.sum(), len(CLASES)
    return {i: float(total / (k * n[c])) for i, c in enumerate(CLASES)}


# ------------------------------------------------------------------------------------------- modelos
def _rama(nombre: str, entrada, entrenable: bool):
    import tensorflow as tf
    from tensorflow.keras import applications as A, layers

    tabla = {
        "vgg16": (A.VGG16, A.vgg16.preprocess_input),
        "resnet50": (A.ResNet50, A.resnet50.preprocess_input),
        "mobilenetv2": (A.MobileNetV2, A.mobilenet_v2.preprocess_input),
        "inceptionv3": (A.InceptionV3, A.inception_v3.preprocess_input),
    }
    clase, prep = tabla[nombre]
    base = clase(include_top=False, weights="imagenet", input_shape=(TAM, TAM, 3))
    base.trainable = entrenable
    x = layers.Lambda(prep, name=f"prep_{nombre}")(entrada)
    x = base(x, training=False)  # BatchNorm en modo inferencia también al ajustar
    return layers.GlobalAveragePooling2D(name=f"gap_{nombre}")(x), base


def construir_modelo(redes: list[str], entrenable: bool = False):
    """Una sola red = modelo individual (baseline VGG-16 o ablación). Varias = fusión tardía (Ksibi et al., 2026):
    cada red → GAP → concatenación → densa → dropout 0,3 → softmax de 5 clases."""
    import tensorflow as tf
    from tensorflow.keras import layers

    entrada = layers.Input((TAM, TAM, 3), name="imagen")
    ramas = [_rama(r, entrada, entrenable) for r in redes]
    x = ramas[0][0] if len(ramas) == 1 else layers.Concatenate(name="fusion")([g for g, _ in ramas])
    x = layers.Dense(256, activation="relu", name="densa")(x)
    x = layers.Dropout(DROPOUT, name="dropout")(x)
    salida = layers.Dense(len(CLASES), activation="softmax", name="clases")(x)
    modelo = tf.keras.Model(entrada, salida, name="fusion_" + "_".join(redes) if len(redes) > 1 else redes[0])
    modelo.compile(optimizer=tf.keras.optimizers.Adam(LR), loss="categorical_crossentropy", metrics=["accuracy"])
    return modelo, [b for _, b in ramas]


def entrenar(nombre: str, redes: list[str], df: pd.DataFrame, salida: Path, pliegue: int = 0,
             sana: pd.DataFrame | None = None, guardar_modelo: bool = False,
             usar_pesos_clase: bool = True, capas_ajuste_fino: int = 0):
    """Entrena la vuelta `pliegue` y guarda la historia y las predicciones por imagen de prueba (para McNemar).

    Devuelve (None, pred): el modelo se libera dentro de la función para no agotar la RAM entre vueltas.
    Si las predicciones de esa vuelta ya existen, no vuelve a entrenar: así se puede retomar si Colab se desconecta.
    Si se pasa `sana` (piel sana, fuera de clase), el mismo modelo la predice y se guarda en sana_pred_*.csv.
    Con guardar_modelo=True se guarda el .keras; como usa capas Lambda, para volver a cargarlo hace falta
    tf.keras.models.load_model(ruta, safe_mode=False). La evaluación (12) solo usa los CSV.

    capas_ajuste_fino > 0 añade una segunda fase: descongela las últimas N capas de cada red y sigue con lr 1e-5.
    """
    semilla = SEMILLAS_EXPERIMENTO[pliegue]
    etiqueta = f"{nombre}_p{pliegue}"
    salida.mkdir(parents=True, exist_ok=True)
    ruta_pred = salida / f"pred_{etiqueta}.csv"
    if ruta_pred.exists():
        print(f"{etiqueta}: ya estaba entrenado, se reutiliza {ruta_pred.name}")
        return None, pd.read_csv(ruta_pred)

    import gc

    import tensorflow as tf

    # Memoria: cada vuelta construye un modelo nuevo (la fusión carga 3 redes ImageNet). Sin esto, los grafos de las
    # vueltas anteriores se acumulan en la RAM de Colab hasta que el entorno se reinicia (5 pliegues + 15 de ablación).
    tf.keras.backend.clear_session()
    gc.collect()

    df = asignar_split(df, pliegue)
    tf.keras.utils.set_random_seed(semilla)
    tr, va, te = generadores(df, semilla)
    pesos = pesos_clase(df) if usar_pesos_clase else None
    modelo, bases = construir_modelo(redes)
    parar = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=PACIENCIA, restore_best_weights=True)
    hist = modelo.fit(tr, validation_data=va, epochs=EPOCAS_MAX, class_weight=pesos, callbacks=[parar])
    historias = [pd.DataFrame(hist.history).assign(fase=1)]

    if capas_ajuste_fino > 0:
        for b in bases:
            b.trainable = True
            for capa in b.layers[:-capas_ajuste_fino]:
                capa.trainable = False
        modelo.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss="categorical_crossentropy", metrics=["accuracy"])
        hist2 = modelo.fit(tr, validation_data=va, epochs=EPOCAS_MAX, class_weight=pesos, callbacks=[parar])
        historias.append(pd.DataFrame(hist2.history).assign(fase=2))

    pd.concat(historias).to_csv(salida / f"historia_{etiqueta}.csv", index=False)
    if guardar_modelo:
        modelo.save(salida / f"modelo_{etiqueta}.keras")
    if sana is not None:
        predecir_externo(modelo, sana, nombre, pliegue).to_csv(salida / f"sana_pred_{etiqueta}.csv", index=False)
    prob = modelo.predict(te)
    # Las predicciones de prueba se escriben al final: su archivo marca que la vuelta terminó completa.
    pred = guardar_predicciones(df[df.split == "prueba"], prob, nombre, pliegue, ruta_pred)

    # Se libera el modelo antes de volver: si el cuaderno lo guardara en una variable, seguiría ocupando RAM
    # durante la vuelta siguiente. Los cuadernos solo usan `pred`.
    del modelo, bases, tr, va, te, hist
    tf.keras.backend.clear_session()
    gc.collect()
    return None, pred


def guardar_predicciones(prueba: pd.DataFrame, prob: np.ndarray, nombre: str, pliegue: int, ruta: Path):
    """flow_from_dataframe con shuffle=False respeta el orden del DataFrame."""
    assert len(prueba) == len(prob)
    out = prueba[["md5hash", "clase", "fitzpatrick_scale", "grupo_final"]].reset_index(drop=True).copy()
    for i, c in enumerate(CLASES):
        out[f"p_{c}"] = prob[:, i]
    out["pred"] = [CLASES[i] for i in prob.argmax(1)]
    out["modelo"], out["pliegue"], out["semilla"] = nombre, pliegue, SEMILLAS_EXPERIMENTO[pliegue]
    out.to_csv(ruta, index=False)
    return out


def unir_pliegues(preds: list[pd.DataFrame]) -> pd.DataFrame:
    """Une las predicciones fuera de pliegue de un modelo: cada imagen aparece una sola vez, predicha por el
    modelo que no la vio ni en entrenamiento ni en validación."""
    assert preds, "sin predicciones"
    out = pd.concat(preds, ignore_index=True)
    assert out.md5hash.is_unique, "una imagen aparece en la prueba de dos pliegues"
    return out


# ----------------------------------------------------------------------------------------- evaluación
def metricas(pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Precisión, recall y F1 por clase + F1 macro; y la matriz de confusión (filas = real)."""
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    p, r, f, n = precision_recall_fscore_support(pred.clase, pred.pred, labels=CLASES, zero_division=0)
    tabla = pd.DataFrame({"precision": p, "recall": r, "f1": f, "n": n}, index=CLASES)
    tabla.loc["macro"] = [p.mean(), r.mean(), f.mean(), n.sum()]
    cm = pd.DataFrame(confusion_matrix(pred.clase, pred.pred, labels=CLASES), index=CLASES, columns=CLASES)
    return tabla, cm


def _emparejar(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    cols = ["md5hash", "clase", "pred"] + (["grupo_final"] if "grupo_final" in a.columns else [])
    m = a[cols].merge(b[["md5hash", "pred"]], on="md5hash", suffixes=("_a", "_b"))
    assert len(m) == len(a) == len(b), "los dos modelos deben evaluarse sobre las mismas imágenes"
    return m


def mcnemar(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """McNemar sobre las mismas imágenes de prueba (guía sem07, escenario B y caso 6).

    a = modelo de referencia (VGG-16), b = modelo propuesto (fusión). Diferencia = exactitud(b) − exactitud(a).
    Celdas con la notación de la guía, desde el propuesto: a_ambos, b_solo_propuesto, c_solo_referencia, d_ninguno.
    Devuelve la χ² con corrección de continuidad (como la guía), el p exacto (binomial) y el IC 95 % de Wald pareado.
    """
    from scipy.stats import binomtest, chi2

    m = _emparejar(a, b)
    ok_a, ok_b = m.pred_a == m.clase, m.pred_b == m.clase
    n = len(m)
    bb, cc = int((ok_b & ~ok_a).sum()), int((ok_a & ~ok_b).sum())
    dif = (bb - cc) / n
    ee = np.sqrt(max((bb + cc) - (bb - cc) ** 2 / n, 0.0)) / n
    x2 = (abs(bb - cc) - 1) ** 2 / (bb + cc) if bb + cc else 0.0
    return {"n": n, "a_ambos": int((ok_a & ok_b).sum()), "b_solo_propuesto": bb, "c_solo_referencia": cc,
            "d_ninguno": int((~ok_a & ~ok_b).sum()),
            "exactitud_referencia": float(ok_a.mean()), "exactitud_propuesto": float(ok_b.mean()),
            "dif_exactitud": dif, "ic95_inf": float(dif - 1.96 * ee), "ic95_sup": float(dif + 1.96 * ee),
            "chi2": float(x2), "p_chi2": float(chi2.sf(x2, 1)) if bb + cc else 1.0,
            "p_exacto": float(binomtest(bb, bb + cc, 0.5).pvalue) if bb + cc else 1.0,
            # H1 (direccional): el propuesto acierta más. Fijado antes de entrenar: se apoya si el IC queda entero
            # por encima de 0, se refuta si queda entero por debajo y no es concluyente si contiene el 0.
            "apoya_H1": bool(dif - 1.96 * ee > 0),
            "decision": "apoyada" if dif - 1.96 * ee > 0 else "refutada" if dif + 1.96 * ee < 0 else "no concluyente"}


def voto_mayoria(preds: list[pd.DataFrame]) -> pd.DataFrame:
    """Predicción por imagen por voto de mayoría entre semillas (guía sem07, caso 3).

    Empates: gana la clase con mayor probabilidad media. Conserva las probabilidades medias.
    """
    assert preds, "sin predicciones"
    base = preds[0][["md5hash", "clase", "fitzpatrick_scale"]].reset_index(drop=True)
    for p in preds[1:]:
        assert (p.md5hash.to_numpy() == base.md5hash.to_numpy()).all(), "las semillas deben predecir las mismas imágenes"
    votos = np.zeros((len(base), len(CLASES)))
    prob = np.zeros((len(base), len(CLASES)))
    for p in preds:
        idx = p.pred.map({c: i for i, c in enumerate(CLASES)}).to_numpy()
        votos[np.arange(len(base)), idx] += 1
        prob += p[[f"p_{c}" for c in CLASES]].to_numpy() / len(preds)
    clave = votos + prob * 1e-3          # desempate por probabilidad media (nunca supera un voto)
    out = base.copy()
    for i, c in enumerate(CLASES):
        out[f"p_{c}"] = prob[:, i]
    out["pred"] = [CLASES[i] for i in clave.argmax(1)]
    return out


def _f1_clase(clase_real: np.ndarray, pred: np.ndarray, clase: str) -> float:
    vp = np.sum((pred == clase) & (clase_real == clase))
    fp = np.sum((pred == clase) & (clase_real != clase))
    fn = np.sum((pred != clase) & (clase_real == clase))
    return float(2 * vp / (2 * vp + fp + fn)) if vp + fp + fn else 0.0


def ic_diferencia_f1(a: pd.DataFrame, b: pd.DataFrame, clase: str = "PCT_pseudoporfiria",
                     margen: float = MARGEN_H2, n_boot: int = 10_000, semilla: int = 0) -> dict:
    """H2: IC 95 % de F1(b) − F1(a) en una clase, por bootstrap pareado sobre las imágenes de prueba.

    Se remuestrea con reemplazo y en cada remuestra se recalcula el F1 de los dos modelos (sem10 diap. 23).
    La unidad que se remuestrea es el grupo de duplicados (`grupo_final`), no la imagen: las copias de una misma
    foto no son observaciones independientes. Sin esa columna, cada imagen es su propio grupo.
    Decisión fijada antes de entrenar (sem07 diap. 27–29): H2 se apoya si el límite inferior supera el margen,
    se refuta si el límite superior queda por debajo, y no es concluyente si el IC contiene el margen.
    """
    m = _emparejar(a, b)
    y, pa, pb = m.clase.to_numpy(), m.pred_a.to_numpy(), m.pred_b.to_numpy()
    grupos = m.grupo_final.to_numpy() if "grupo_final" in m.columns else np.arange(len(m))
    # Por grupo: verdaderos positivos, falsos positivos y falsos negativos de cada modelo para la clase.
    conteos = np.stack([(pa == clase) & (y == clase), (pa == clase) & (y != clase), (pa != clase) & (y == clase),
                        (pb == clase) & (y == clase), (pb == clase) & (y != clase), (pb != clase) & (y == clase)], 1)
    por_grupo = pd.DataFrame(conteos.astype(int)).groupby(grupos).sum().to_numpy()
    g = len(por_grupo)

    def f1(vp, fp, fn):
        den = 2 * vp + fp + fn
        return np.where(den > 0, 2 * vp / np.maximum(den, 1), 0.0)

    rng = np.random.default_rng(semilla)
    difs = []
    for _ in range(0, n_boot, 1000):
        s = por_grupo[rng.integers(0, g, size=(min(1000, n_boot), g))].sum(1)
        difs.append(f1(s[:, 3], s[:, 4], s[:, 5]) - f1(s[:, 0], s[:, 1], s[:, 2]))
    difs = np.concatenate(difs)[:n_boot]
    dif = _f1_clase(y, pb, clase) - _f1_clase(y, pa, clase)
    inf, sup = np.percentile(difs, [2.5, 97.5])
    decision = "apoyada" if inf > margen else "refutada" if sup < margen else "no concluyente"
    return {"clase": clase, "n_imagenes": len(m), "n_grupos": g, "n_clase": int((y == clase).sum()),
            "f1_referencia": _f1_clase(y, pa, clase), "f1_propuesto": _f1_clase(y, pb, clase),
            "dif_f1": dif, "ic95_inf": float(inf), "ic95_sup": float(sup), "margen": margen,
            "apoya_H2": bool(inf > margen), "decision": decision}


def t_pareada(difs: list[float], margen: float = 0.0) -> dict:
    """IC 95 % con la t pareada sobre las diferencias por ejecución (guía sem07, caso 5). Necesita ≥ 2.

    Con validación cruzada cada ejecución es un pliegue. Los pliegues comparten imágenes de entrenamiento, así que
    no son independientes y este IC tiende a ser estrecho de más: es un complemento, no la prueba de H2."""
    from scipy.stats import t as dist_t

    d = np.asarray(difs, dtype=float)
    if len(d) < 2:
        return {"n_ejecuciones": len(d), "media": float(d.mean()) if len(d) else np.nan,
                "nota": "hace falta ≥ 2 ejecuciones"}
    ee = d.std(ddof=1) / np.sqrt(len(d))
    tc = dist_t.ppf(0.975, len(d) - 1)
    return {"n_ejecuciones": len(d), "media": float(d.mean()), "desv": float(d.std(ddof=1)),
            "ic95_inf": float(d.mean() - tc * ee), "ic95_sup": float(d.mean() + tc * ee),
            "margen": margen, "supera_margen": bool(d.mean() - tc * ee > margen)}


def ic_wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """IC de Wilson para una proporción k/n (sem10 diap. 39)."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    centro = (p + z * z / (2 * n)) / (1 + z * z / n)
    medio = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (float(centro - medio), float(centro + medio))


def recall_con_ic(pred: pd.DataFrame) -> pd.DataFrame:
    """Recall por clase con su IC de Wilson y el n de la clase en prueba."""
    filas = []
    for c in CLASES:
        sub = pred[pred.clase == c]
        k = int((sub.pred == c).sum())
        inf, sup = ic_wilson(k, len(sub))
        filas.append({"clase": c, "n": len(sub), "aciertos": k,
                      "recall": k / len(sub) if len(sub) else np.nan, "ic95_inf": inf, "ic95_sup": sup})
    return pd.DataFrame(filas)


def registro_ejecuciones(preds: dict[str, pd.DataFrame], version_datos: str) -> pd.DataFrame:
    """Una fila por ejecución (modelo × pliegue) con cada métrica (sem10 diap. 42)."""
    filas = []
    for clave, p in preds.items():
        modelo, pliegue = clave.rsplit("_p", 1)
        tabla, _ = metricas(p)
        fila = {"modelo": modelo, "pliegue": int(pliegue), "semilla": SEMILLAS_EXPERIMENTO[int(pliegue)],
                "version_datos": version_datos, "n_prueba": len(p),
                "exactitud": float((p.clase == p.pred).mean()), "f1_macro": float(tabla.loc["macro", "f1"])}
        fila.update({f"f1_{c}": float(tabla.loc[c, "f1"]) for c in CLASES})
        filas.append(fila)
    return pd.DataFrame(filas).sort_values(["modelo", "pliegue"]).reset_index(drop=True)


def resumen_ejecuciones(registro: pd.DataFrame) -> pd.DataFrame:
    """Media ± desviación estándar por modelo sobre todos los pliegues, nunca la mejor ejecución (sem10 diap. 45)."""
    metricas_cols = [c for c in registro.columns if c.startswith(("exactitud", "f1_"))]
    g = registro.groupby("modelo")[metricas_cols]
    media, desv, n = g.mean(), g.std(ddof=1), g.size()
    out = media.round(3).astype(str) + " ± " + desv.round(3).fillna(0).astype(str)
    out.insert(0, "n_ejecuciones", n)
    return out


def errores_confianza(pred: pd.DataFrame) -> pd.DataFrame:
    """Imágenes de prueba mal clasificadas, de la más segura a la menos (sem10 diap. 19; sem12 diap. 35).

    Los errores con alta confianza son los primeros candidatos a imagen defectuosa o a etiqueta errónea.
    """
    p = pred[[f"p_{c}" for c in CLASES]].to_numpy()
    out = pred.assign(conf_pred=p.max(1),
                      p_clase_real=[row[f"p_{row.clase}"] for _, row in pred.iterrows()])
    out = out[out.clase != out.pred]
    return out[["md5hash", "clase", "pred", "conf_pred", "p_clase_real", "fitzpatrick_scale"]] \
        .sort_values("conf_pred", ascending=False).reset_index(drop=True)


def grupo_fototipo(x) -> str:
    if pd.isna(x) or x == -1:
        return "desconocido"
    return "I-II" if x <= 2 else "III-IV" if x <= 4 else "V-VI"


def f1_por_fototipo(pred: pd.DataFrame) -> pd.DataFrame:
    """Análisis secundario y descriptivo (briefing 5.2): F1 macro y n por grupo de fototipo."""
    from sklearn.metrics import f1_score

    filas = []
    for g, sub in pred.assign(fototipo=pred.fitzpatrick_scale.map(grupo_fototipo)).groupby("fototipo"):
        filas.append({"fototipo": g, "n": len(sub),
                      "f1_macro": f1_score(sub.clase, sub.pred, labels=CLASES, average="macro", zero_division=0),
                      "exactitud": float((sub.clase == sub.pred).mean())})
    return pd.DataFrame(filas)


# ------------------------------------------------------------------------- piel sana (fuera de clase)
def cargar_piel_sana(paquete: Path) -> pd.DataFrame | None:
    """Lee piel_sana_v1.csv (salida de 11_piel_sana.py) si el paquete lo trae. No se entrena con él."""
    paquete = Path(paquete)
    csv = paquete / "piel_sana_v1.csv"
    if not csv.exists():
        return None
    df = pd.read_csv(csv)
    df["ruta"] = [str(paquete / "piel_sana" / a) for a in df.archivo]
    faltan = [r for r in df.ruta if not Path(r).exists()]
    assert not faltan, f"{len(faltan)} imágenes de piel sana no están en el paquete (ej. {faltan[:2]})"
    return df


def predecir_externo(modelo, df: pd.DataFrame, nombre: str, pliegue: int) -> pd.DataFrame:
    """Probabilidades de un modelo ya entrenado sobre imágenes que no son de las 5 clases.

    Mismo preprocesado que la prueba (sin aumentación, 0-255; cada red aplica su preprocess_input).
    """
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    gen = ImageDataGenerator().flow_from_dataframe(df, x_col="ruta", y_col=None, class_mode=None,
                                                   target_size=(TAM, TAM), batch_size=LOTE, shuffle=False)
    prob = modelo.predict(gen)
    assert len(prob) == len(df)
    out = df[["md5hash", "fuente", "fitzpatrick_scale", "grupo_fototipo"]].reset_index(drop=True).copy()
    for i, c in enumerate(CLASES):
        out[f"p_{c}"] = prob[:, i]
    out["pred"] = [CLASES[i] for i in prob.argmax(1)]
    out["modelo"], out["pliegue"] = nombre, pliegue
    return out


def fuera_de_clase(pred: pd.DataFrame) -> pd.DataFrame:
    """Descriptivo por grupo de fototipo: cuánto «PCT» ve el modelo en piel sana y con qué seguridad.

    Sin F1: la piel sana no pertenece a ninguna de las 5 clases. Un buen modelo debería mostrar confianza
    baja (entropía alta) y pocas predicciones de PCT, y parecido en todos los grupos.
    """
    p = pred[[f"p_{c}" for c in CLASES]].to_numpy()
    d = pred.assign(conf_max=p.max(1),
                    entropia=-(p * np.log(np.clip(p, 1e-12, 1))).sum(1) / np.log(len(CLASES)),
                    es_pct=pred.pred == "PCT_pseudoporfiria")
    filas = []
    for g, sub in list(d.groupby("grupo_fototipo")) + [("total", d)]:
        filas.append({"fototipo": g, "n": len(sub),
                      "tasa_pred_PCT": float(sub.es_pct.mean()),
                      "p_PCT_media": float(sub["p_PCT_pseudoporfiria"].mean()),
                      "conf_max_media": float(sub.conf_max.mean()),
                      "entropia_norm_media": float(sub.entropia.mean())})
    return pd.DataFrame(filas)
