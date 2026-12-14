"""Verificación independiente y tablas para el artículo. Solo lee CSV. Uso: python -I analisis.py <carpeta resultados>"""
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(sys.argv[1])
C = ["PCT_pseudoporfiria", "fotodermatosis", "liquen_plano", "epidermolisis_ampollosa", "penfigoide_gestacional"]
M = ["vgg16", "fusion", "resnet50", "mobilenetv2", "inceptionv3"]
pd.set_option("display.width", 250)

P = {m: pd.concat([pd.read_csv(R / f"pred_{m}_p{k}.csv") for k in range(5)]) for m in M}
print("== integridad")
ref = P["vgg16"].sort_values("md5hash").reset_index(drop=True)
for m in M:
    d = P[m].sort_values("md5hash").reset_index(drop=True)
    P[m] = d
    print(m, len(d), d.md5hash.nunique(), "mismas:", (d.md5hash == ref.md5hash).all(), "clase igual:", (d.clase == ref.clase).all(),
          "pliegues:", sorted(d.pliegue.unique()), "semillas:", sorted(d.semilla.unique()),
          "grupo en >1 pliegue:", int((d.groupby("grupo_final").pliegue.nunique() > 1).sum()))
print("grupos:", ref.grupo_final.nunique(), "por clase:", ref.clase.value_counts().to_dict())
print("archivos piloto:", [f.name for f in R.glob("*_s42*")])


def f1c(y, p, c):
    tp = ((y == c) & (p == c)).sum()
    pr = tp / max((p == c).sum(), 1)
    rc = tp / max((y == c).sum(), 1)
    return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)


y = ref.clase.values
print("\n== por clase (predicciones agrupadas de los 5 pliegues)")
for m in M:
    p = P[m].pred.values
    fila = [f"{m:12s} exact={np.mean(y == p):.4f}"]
    f1s = []
    for c in C:
        pr, rc, f = f1c(y, p, c)
        f1s.append(f)
        fila.append(f"{c[:6]} P={pr:.3f} R={rc:.3f} F={f:.3f}")
    print(" | ".join(fila), f"| F1macro={np.mean(f1s):.4f}")

print("\n== matrices de confusión (filas real, columnas predicha)")
for m in ["vgg16", "fusion"]:
    print(m)
    print(pd.crosstab(pd.Categorical(y, C), pd.Categorical(P[m].pred.values, C), dropna=False).to_string())


def mcnemar(a, b):
    """a, b: aciertos booleanos de referencia y propuesto."""
    bb = int((~a & b).sum())
    cc = int((a & ~b).sum())
    n = bb + cc
    pex = min(1.0, 2 * sum(comb(n, i) for i in range(0, min(bb, cc) + 1)) / 2 ** n)
    chi = (abs(bb - cc) - 1) ** 2 / n if n else 0
    d = (bb - cc) / len(a)
    se = np.sqrt(bb + cc - (bb - cc) ** 2 / len(a)) / len(a)
    return bb, cc, chi, pex, d, d - 1.96 * se, d + 1.96 * se


def boot(pa, pb, B=10000, seed=0):
    """IC bootstrap por grupos de la diferencia de F1 de PCT y de exactitud (propuesto - referencia)."""
    rng = np.random.default_rng(seed)
    g = ref.grupo_final.values
    ug, inv = np.unique(g, return_inverse=True)
    idx = [np.where(inv == i)[0] for i in range(len(ug))]
    df1, dac = [], []
    for _ in range(B):
        s = np.concatenate([idx[i] for i in rng.integers(0, len(ug), len(ug))])
        ys = y[s]
        df1.append(f1c(ys, pb[s], C[0])[2] - f1c(ys, pa[s], C[0])[2])
        dac.append(np.mean(ys == pb[s]) - np.mean(ys == pa[s]))
    return np.percentile(df1, [2.5, 97.5]), np.percentile(dac, [2.5, 97.5])


print("\n== H1 y H2 recalculadas (fusión - VGG-16)")
a, b = P["vgg16"].pred.values == y, P["fusion"].pred.values == y
print("a_ambos", int((a & b).sum()), "d_ninguno", int((~a & ~b).sum()), "McNemar b,c,chi2,p_exacto,dif,ic:", mcnemar(a, b))
ic_f, ic_a = boot(P["vgg16"].pred.values, P["fusion"].pred.values)
print("dif F1 PCT:", f1c(y, P["fusion"].pred.values, C[0])[2] - f1c(y, P["vgg16"].pred.values, C[0])[2], "IC boot:", ic_f, "| IC boot dif exactitud:", ic_a)
print(pd.read_csv(R / "hipotesis.csv")[["hipotesis", "decision", "dif_exactitud", "dif_f1", "ic95_inf", "ic95_sup", "p_exacto"]].to_string())

print("\n== ablación: fusión frente a cada red sola (exploratorio)")
for m in ["resnet50", "mobilenetv2", "inceptionv3"]:
    am = P[m].pred.values == y
    bb, cc, chi, pex, d, lo, hi = mcnemar(am, b)
    icf, _ = boot(P[m].pred.values, P["fusion"].pred.values)
    print(f"{m:12s} dif exact={d:+.4f} [{lo:+.4f};{hi:+.4f}] p={pex:.4f} b={bb} c={cc} | dif F1 PCT={f1c(y, P['fusion'].pred.values, C[0])[2] - f1c(y, P[m].pred.values, C[0])[2]:+.4f} [{icf[0]:+.4f};{icf[1]:+.4f}]")

print("\n== media y desviación por pliegue (registro_ejecuciones)")
reg = pd.read_csv(R / "registro_ejecuciones.csv")
print(reg.groupby("modelo")[["exactitud", "f1_macro", "f1_PCT_pseudoporfiria"]].agg(["mean", "std"]).round(4).to_string())
piv = reg.pivot(index="pliegue", columns="modelo", values="exactitud")
print("pliegues donde fusión > vgg16 (exactitud):", int((piv.fusion > piv.vgg16).sum()), "| F1 PCT:",
      int((reg.pivot(index="pliegue", columns="modelo", values="f1_PCT_pseudoporfiria").pipe(lambda q: q.fusion > q.vgg16)).sum()))

print("\n== por fototipo (exploratorio)")
ft = ref.fitzpatrick_scale.values
grp = np.where(ft <= 0, "sin dato", np.where(ft <= 2, "I-II", np.where(ft <= 4, "III-IV", "V-VI")))
for g in ["I-II", "III-IV", "V-VI", "sin dato"]:
    k = grp == g
    if k.sum():
        print(g, "n=", int(k.sum()), "n PCT=", int((y[k] == C[0]).sum()),
              " | ".join(f"{m}: exact={np.mean(y[k] == P[m].pred.values[k]):.3f} F1pct={f1c(y[k], P[m].pred.values[k], C[0])[2]:.3f}" for m in ["vgg16", "fusion"]))

print("\n== piel sana: clase predicha (suma de los 5 pliegues, 137 x 5)")
for m in ["vgg16", "fusion"]:
    s = pd.concat([pd.read_csv(R / f"sana_pred_{m}_p{k}.csv") for k in range(5)], ignore_index=True)
    print(m, len(s), s.md5hash.nunique(), (s.pred.value_counts(normalize=True).round(3)).to_dict())
    print(pd.crosstab(s.pliegue, s.pred).to_string())
    conf = s[["p_" + c for c in C]].max(axis=1)
    print("  confianza máxima media:", round(conf.mean(), 3), "| >0,9:", round((conf > 0.9).mean(), 3))

print("\n== errores de mayor confianza")
e = pd.read_csv(R / "errores_confianza.csv")
print(e.columns.tolist(), len(e))
print(e.head(12).to_string())
print(pd.crosstab(e.clase, e.pred).to_string())
print("errores con confianza >0,9:", int((e.conf_pred > 0.9).sum()))

print("\n== historia: épocas y curvas medias")
for m in ["vgg16", "fusion"]:
    hs = [pd.read_csv(R / f"historia_{m}_p{k}.csv") for k in range(5)]
    print(m, "épocas por pliegue:", [len(h) for h in hs], "fases:", sorted(set(pd.concat(hs).fase)),
          "mejor val_loss por pliegue (época):", [int(h.val_loss.idxmin()) + 1 for h in hs])
    n = min(len(h) for h in hs)
    med = sum(h.iloc[:n][["accuracy", "loss", "val_accuracy", "val_loss"]].values for h in hs) / 5
    print("  epoca acc loss val_acc val_loss (media de 5 pliegues, hasta la época común", n, ")")
    for i, r in enumerate(med, 1):
        print("  ", i, " ".join(f"{v:.3f}" for v in r))
