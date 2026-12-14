"""Genera RESULTADOS.md (y la figura de curvas) a partir de los CSV de resultados/. No entrena ni usa imágenes.

Uso, desde la raíz del repositorio:  python scripts/14_generar_resultados_md.py
La figura de curvas necesita matplotlib; si no está instalado, se conserva la existente.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
R = RAIZ / "resultados"
C = ["PCT_pseudoporfiria", "fotodermatosis", "liquen_plano", "epidermolisis_ampollosa", "penfigoide_gestacional"]
NC = ["PCT/pseudoporfiria", "Fotodermatosis", "Liquen plano", "Epidermólisis ampollosa", "Penfigoide gestacional"]
M = {"vgg16": "VGG-16 (línea base)", "fusion": "**Fusión tardía**", "resnet50": "ResNet50 sola",
     "mobilenetv2": "MobileNetV2 sola", "inceptionv3": "InceptionV3 sola"}

P = {m: pd.concat([pd.read_csv(R / f"pred_{m}_p{k}.csv") for k in range(5)]).sort_values("md5hash", ignore_index=True)
     for m in M}
ref = P["vgg16"]
y = ref.clase.values
for m in M:
    assert len(P[m]) == 841 and (P[m].md5hash == ref.md5hash).all() and (P[m].clase == ref.clase).all()


def prf(y, p, c):
    tp = ((y == c) & (p == c)).sum()
    pr, rc = tp / max((p == c).sum(), 1), tp / max((y == c).sum(), 1)
    return pr, rc, 2 * pr * rc / (pr + rc) if pr + rc else 0.0


def bootstrap(pa, pb, B=10000):
    """IC 95 % de la diferencia de F1 de PCT/pseudoporfiria, remuestreando grupos de duplicados."""
    rng = np.random.default_rng(0)
    _, inv = np.unique(ref.grupo_final.values, return_inverse=True)
    idx = [np.where(inv == i)[0] for i in range(inv.max() + 1)]
    d = []
    for _ in range(B):
        s = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        d.append(prf(y[s], pb[s], C[0])[2] - prf(y[s], pa[s], C[0])[2])
    return np.percentile(d, [2.5, 97.5]) * 100


def dif_exactitud(a, b):
    b_, c_, n = (~a & b).sum(), (a & ~b).sum(), len(a)
    d = (b_ - c_) / n
    e = 1.96 * np.sqrt(b_ + c_ - (b_ - c_) ** 2 / n) / n
    return d * 100, (d - e) * 100, (d + e) * 100


def tabla(cab, filas):
    return "\n".join(["| " + " | ".join(cab) + " |", "|" + "---|" * len(cab)] + ["| " + " | ".join(map(str, f)) + " |" for f in filas])


pred = {m: P[m].pred.values for m in M}
f1 = {m: [prf(y, pred[m], c) for c in C] for m in M}
reg = pd.read_csv(R / "registro_ejecuciones.csv")
H = pd.read_csv(R / "hipotesis.csv").set_index("hipotesis")
h1, h2 = H.loc["H1"], H.loc["H2"]
sd = reg.groupby("modelo")[["exactitud", "f1_PCT_pseudoporfiria", "f1_macro"]].std()

t = []
t.append(f"""# Resultados

Resultados completos del estudio «Clasificación de patrones cutáneos de porfiria cutánea tarda y condiciones visualmente
similares en imágenes clínicas de Fitzpatrick 17k: fusión tardía de CNN preentrenadas frente a VGG-16».

Este archivo se genera con `scripts/14_generar_resultados_md.py` a partir de los CSV de `resultados/`: ninguna cifra se
escribió a mano. **El modelo no diagnostica la porfiria cutánea tarda (PCT).** No se incluyen imágenes de los conjuntos
de datos.

- **Datos:** {len(y)} imágenes de 5 clases, en {ref.grupo_final.nunique()} grupos de duplicados.
- **Evaluación:** validación cruzada de 5 pliegues. Cada imagen se predice una sola vez, con un modelo que no la vio.
- **Métricas:** exactitud, precisión, recall y F1. En todas, un valor más alto es mejor.
- **IC 95 %:** intervalo de confianza del 95 %. Las diferencias están en puntos porcentuales.

## 1. Hipótesis

La regla se fijó antes de entrenar. H1 queda apoyada si todo el IC es mayor que 0; H2, si todo el IC es mayor que 5.
""")
t.append(tabla(["Hipótesis", "VGG-16", "Fusión tardía", "Diferencia", "IC 95 %", "Decisión"], [
    ["H1: la fusión supera al VGG-16 en exactitud", f"{h1.exactitud_referencia*100:.1f} %", f"{h1.exactitud_propuesto*100:.1f} %",
     f"+{h1.dif_exactitud*100:.1f}", f"{h1.ic95_inf*100:.1f} a {h1.ic95_sup*100:.1f}", h1.decision],
    ["H2: la fusión aumenta el F1 de PCT/pseudoporfiria en al menos 5 puntos", f"{h2.f1_referencia:.3f}", f"{h2.f1_propuesto:.3f}",
     f"+{h2.dif_f1*100:.1f}", f"{h2.ic95_inf*100:.1f} a {h2.ic95_sup*100:.1f}", h2.decision]]))
t.append(f"""
**Prueba de McNemar (H1):** los dos modelos aciertan en {h1.a_ambos:.0f} imágenes; solo la fusión, en {h1.b_solo_propuesto:.0f}; solo el
VGG-16, en {h1.c_solo_referencia:.0f}; ninguno, en {h1.d_ninguno:.0f}. χ² = {h1.chi2:.1f} con corrección de continuidad; p exacto = {h1.p_exacto:.1e}.

**Bootstrap (H2):** pareado, 10 000 remuestras de grupos de duplicados.

Fuente: `hipotesis.csv`.

## 2. Los cinco modelos

Entre paréntesis, la desviación estándar de los cinco pliegues.
""")
t.append(tabla(["Modelo", "Exactitud (%)", "F1 de PCT/pseudoporfiria", "F1 macro"], [
    [M[m], f"{np.mean(y == pred[m])*100:.1f} ({sd.exactitud[m]*100:.1f})", f"{f1[m][0][2]:.3f} ({sd.f1_PCT_pseudoporfiria[m]:.3f})",
     f"{np.mean([v[2] for v in f1[m]]):.3f} ({sd.f1_macro[m]:.3f})"] for m in M]))
t.append("\n### Fusión frente a cada red por separado (exploratorio)\n")
filas = []
for m in ["resnet50", "mobilenetv2", "inceptionv3"]:
    d, lo, hi = dif_exactitud(pred[m] == y, pred["fusion"] == y)
    a, b = bootstrap(pred[m], pred["fusion"])
    filas.append([M[m], f"{d:+.1f} ({lo:.1f} a {hi:.1f})", f"{(f1['fusion'][0][2]-f1[m][0][2])*100:+.1f} ({a:.1f} a {b:.1f})"])
t.append(tabla(["Comparación con", "Diferencia de exactitud (IC 95 %)", "Diferencia de F1 de PCT/pseudoporfiria (IC 95 %)"], filas))
t.append("""
Si el intervalo contiene el 0, la diferencia no es concluyente. Estas comparaciones no corrigen por multiplicidad.

Fuente: `pred_<modelo>_p<pliegue>.csv` y `registro_ejecuciones.csv`.

## 3. Resultados por pliegue
""")
pv = {c: reg.pivot(index="pliegue", columns="modelo", values=c) for c in ["exactitud", "f1_PCT_pseudoporfiria"]}
t.append(tabla(["Pliegue", "Semilla", "Exactitud VGG-16 (%)", "Exactitud fusión (%)", "F1 de PCT VGG-16", "F1 de PCT fusión"], [
    [k, 42 + k, f"{pv['exactitud'].vgg16[k]*100:.1f}", f"{pv['exactitud'].fusion[k]*100:.1f}", f"{pv['f1_PCT_pseudoporfiria'].vgg16[k]:.3f}",
     f"{pv['f1_PCT_pseudoporfiria'].fusion[k]:.3f}"] for k in range(5)]))
t.append("\nFuente: `registro_ejecuciones.csv`.\n\n## 4. Precisión, recall y F1 por clase\n")
t.append(tabla(["Clase", "Imágenes", "P VGG-16", "R VGG-16", "F1 VGG-16", "P fusión", "R fusión", "F1 fusión"], [
    [n, int((y == c).sum())] + [f"{v:.3f}" for v in f1["vgg16"][i]] + [f"{v:.3f}" for v in f1["fusion"][i]] for i, (c, n) in enumerate(zip(C, NC))]))
t.append("\nP: precisión; R: recall.\n\n## 5. Matrices de confusión\n\nFilas: clase real. Columnas: clase predicha.")
for m, n in [("vgg16", "VGG-16"), ("fusion", "Fusión tardía")]:
    t.append(f"\n**{n}**\n")
    t.append(tabla(["Clase real"] + NC, [[nr] + [f"**{v}**" if i == j else v for j, v in enumerate(((y == r) & (pred[m] == c)).sum() for c in C)]
                                        for i, (r, nr) in enumerate(zip(C, NC))]))
t.append("\n## 6. Rendimiento por fototipo (exploratorio)\n")
ft = ref.fitzpatrick_scale.values
g = np.where(ft <= 0, "Sin dato", np.where(ft <= 2, "I-II", np.where(ft <= 4, "III-IV", "V-VI")))
t.append(tabla(["Fototipo", "Imágenes", "De PCT/pseudoporfiria", "Exactitud VGG-16 (%)", "Exactitud fusión (%)", "F1 de PCT VGG-16", "F1 de PCT fusión"], [
    [k, int((g == k).sum()), int(((g == k) & (y == C[0])).sum())] + [f"{np.mean(y[g == k] == pred[m][g == k])*100:.1f}" for m in ["vgg16", "fusion"]]
    + [f"{prf(y[g == k], pred[m][g == k], C[0])[2]:.3f}" for m in ["vgg16", "fusion"]] for k in ["I-II", "III-IV", "V-VI", "Sin dato"]]))
t.append("""
La exactitud más alta está en V-VI, pero en la fusión el F1 de PCT/pseudoporfiria más bajo entre los grupos con fototipo
también está ahí, con muy pocas imágenes de esa clase. El fototipo está asociado a la clase, así que estos valores no permiten
concluir que el modelo sea equitativo.

## 7. Piel sana: prueba fuera de clase (exploratorio)

Ningún modelo tiene una clase «piel sana». La tabla muestra a qué clase envía cada modelo las 137 manos sanas de 11k Hands,
predichas por los modelos de los cinco pliegues (685 predicciones por modelo).
""")
filas = []
for m, n in [("vgg16", "VGG-16"), ("fusion", "Fusión tardía")]:
    s = pd.concat([pd.read_csv(R / f"sana_pred_{m}_p{k}.csv") for k in range(5)])
    pc = s.groupby("pliegue").pred.apply(lambda v: (v == C[0]).mean() * 100)
    filas.append([n] + [f"{(s.pred == c).mean()*100:.1f}" for c in C] + [f"{pc.min():.1f} a {pc.max():.1f}", f"{s[['p_' + c for c in C]].max(axis=1).mean():.2f}"])
t.append(tabla(["Modelo"] + [n + " (%)" for n in NC] + ["PCT según el pliegue (%)", "Confianza media"], filas))
e = pd.read_csv(R / "errores_confianza.csv")
t.append(f"""
Fuente: `sana_pred_<modelo>_p<pliegue>.csv`.

## 8. Errores de la fusión (exploratorio)

La fusión falla en {len(e)} imágenes; en {(e.conf_pred > 0.9).sum()} de ellas la confianza es mayor que 0.9. Fuente: `errores_confianza.csv`.

## 9. Curvas de entrenamiento

![Pérdida y exactitud de entrenamiento y validación del VGG-16 y de la fusión tardía](resultados/curvas_entrenamiento.png)

Media de los cinco pliegues hasta la última época común. La separación entre entrenamiento y validación indica sobreajuste.
""")
curvas, filas = {}, []
for m, n in [("vgg16", "VGG-16"), ("fusion", "Fusión tardía")]:
    hs = [pd.read_csv(R / f"historia_{m}_p{k}.csv") for k in range(5)]
    k = min(map(len, hs))
    curvas[n] = sum(h[["accuracy", "loss", "val_accuracy", "val_loss"]].iloc[:k] for h in hs) / 5
    filas.append([n, ", ".join(str(len(h)) for h in hs), ", ".join(str(int(h.val_loss.idxmin()) + 1) for h in hs)])
t.append(tabla(["Modelo", "Épocas entrenadas por pliegue", "Época con menor pérdida de validación"], filas))
t.append("""
Fuente: `historia_<modelo>_p<pliegue>.csv`.

## 10. Qué no demuestran estos resultados

- Las etiquetas vienen de atlas en línea, sin confirmación por laboratorio ni biopsia.
- Fitzpatrick 17k no identifica pacientes: dos fotos de una misma persona pueden estar en pliegues distintos.
- Cada pliegue se entrenó una sola vez; no se midió la variación entre semillas.
- La fusión tiene más parámetros entrenables que el VGG-16, así que la mejora no se puede atribuir solo a fusionar.
- Las imágenes no representan a la población peruana y el modelo no se validó con dermatólogos.

## Cómo comprobar las cifras

```bash
python scripts/13_verificacion_resultados.py resultados
python scripts/14_generar_resultados_md.py
```
""")
(RAIZ / "RESULTADOS.md").write_text("\n".join(t), encoding="utf-8", newline="\n")
print("RESULTADOS.md escrito")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("sin matplotlib: se conserva la figura de curvas existente")
else:
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    for n, col in [("VGG-16", "#767676"), ("Fusión tardía", "#0b5cad")]:
        d = curvas[n]
        x = np.arange(1, len(d) + 1)
        for a, tr, va in [(ax[0], "loss", "val_loss"), (ax[1], "accuracy", "val_accuracy")]:
            a.plot(x, d[tr], "--", color=col, label=f"{n}, entrenamiento")
            a.plot(x, d[va], "-", color=col, lw=2, label=f"{n}, validación")
    for a, yl in zip(ax, ["Pérdida", "Exactitud"]):
        a.set(xlabel="Época", ylabel=yl)
        a.xaxis.get_major_locator().set_params(integer=True)
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylim(0)
    ax[1].set_ylim(0, 1)
    ax[0].legend(frameon=False, fontsize=8)
    fig.savefig(R / "curvas_entrenamiento.png", dpi=160)
