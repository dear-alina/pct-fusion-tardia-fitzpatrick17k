"""Fase 1, paso 5: galería HTML para revisar a mano las imágenes en estado `revisar`.

Genera:
  revision/galeria.html  -> se abre en el navegador; las decisiones se guardan solas en el navegador
                            y el botón "Exportar CSV" descarga revision.csv
  revision/revision.csv  -> la misma lista en una plantilla para rellenar (solo se crea si no existe,
                            para no pisar decisiones ya tomadas)

Si existen los rankings de SelfClean (datos_derivados/selfclean/*.csv), se usan para ordenar:
primero lo más sospechoso.

Uso: .venv/Scripts/python scripts/04_galeria_revision.py
     .venv/Scripts/python scripts/04_galeria_revision.py --selfclean
        -> revisión del conjunto de 5 clases: lee revision/lista_selfclean.csv (salida de 08) y crea
           revision/galeria_selfclean.html, que exporta revision_selfclean.csv (ver INSTRUCCIONES_SELFCLEAN.md)
"""
import html
import json
import os
import sys

import pandas as pd

from comun import ESTADO_REGLAS, REVISION, REVISION_CSV, DERIVADOS, buscar_imagen

ORDEN_CLASES = ["PCT", "pseudoporfiria", "penfigoide_gestacional", "epidermolisis_ampollosa",
                "fotodermatosis", "liquen_plano"]
MOTIVOS_EXCLUSION = ["no_es_piel", "collage", "texto_o_marca_de_agua", "lesion_no_visible",
                     "duplicado_no_detectado", "mala_calidad", "otro"]


def ranking_selfclean() -> dict:
    """md5hash -> posición más sospechosa entre off-topic y error de etiqueta (menor = peor)."""
    pos = {}
    for nombre in ["selfclean_off_topic.csv", "selfclean_error_etiqueta.csv"]:
        ruta = DERIVADOS / "selfclean" / nombre
        if ruta.exists():
            for fila in pd.read_csv(ruta).itertuples():
                pos[fila.md5hash] = min(pos.get(fila.md5hash, 10**9), fila.ranking)
    return pos


def main():
    modo_selfclean = "--selfclean" in sys.argv
    est = pd.read_csv(ESTADO_REGLAS)
    rank = ranking_selfclean()
    if modo_selfclean:
        lista = pd.read_csv(REVISION / "lista_selfclean.csv")
        rev = est.merge(lista[["md5hash", "prioridad", "motivo_revision"]], on="md5hash", how="inner")
        assert len(rev) == len(lista), "hay imágenes de la lista que no están en estado_reglas.csv"
        rev["motivo"] = "Prioridad " + rev.prioridad.astype(str) + " · " + rev.motivo_revision
    else:
        rev = est[est.estado == "revisar"].copy()
        rev["prioridad"] = 0
    rev["orden_clase"] = rev.clase_estudio.map({c: i for i, c in enumerate(ORDEN_CLASES)}).fillna(99)
    rev["rank_selfclean"] = rev.md5hash.map(rank)
    rev = rev.sort_values(["prioridad", "orden_clase", "rank_selfclean", "cp_label_error_proba"],
                          ascending=[True, True, True, False], na_position="last")

    REVISION.mkdir(exist_ok=True)
    items = []
    for f in rev.itertuples():
        ruta = buscar_imagen(f.md5hash)
        if ruta is not None:
            src, origen = os.path.relpath(ruta, REVISION).replace(os.sep, "/"), "local"
        else:
            src, origen = f.url, "url_original"
        items.append({
            "md5hash": f.md5hash, "clase": f.clase_estudio, "label": f.label, "subcarpeta": f.subcarpeta_url,
            "fst": f"{f.fitzpatrick_scale} / {f.fitzpatrick_centaur}", "motivo": f.motivo,
            "avisos": f.avisos if isinstance(f.avisos, str) else "",
            "reporte": f.reporte_mensajes if isinstance(f.reporte_mensajes, str) else "",
            "grupo": f"{int(f.grupo_duplicados)} ({int(f.tamano_grupo_duplicados)} img.)"
                     if pd.notna(f.grupo_duplicados) else "—",
            "src": src, "origen": origen,
        })

    if modo_selfclean:
        html_salida, clave, csv_nombre = "galeria_selfclean.html", "revision_selfclean_v1", "revision_selfclean.csv"
    else:
        html_salida, clave, csv_nombre = "galeria.html", "revision_fitz_v1", "revision.csv"

    if modo_selfclean:
        print("Modo --selfclean: las decisiones se exportan desde la galería como revision_selfclean.csv.")
    elif not REVISION_CSV.exists():
        plantilla = rev[["md5hash", "clase_estudio", "motivo"]].rename(columns={"motivo": "motivo_regla"})
        plantilla["decision"] = ""
        plantilla["motivo_exclusion"] = ""
        plantilla["comentario"] = ""
        plantilla.to_csv(REVISION_CSV, index=False)
        print(f"Plantilla creada: {REVISION_CSV}")
    else:
        print(f"{REVISION_CSV} ya existe; no se sobrescribe.")

    (REVISION / html_salida).write_text(PLANTILLA_HTML
                                        .replace("__DATOS__", json.dumps(items, ensure_ascii=False))
                                        .replace("__MOTIVOS__", json.dumps(MOTIVOS_EXCLUSION))
                                        .replace("__CLAVE__", clave)
                                        .replace("__CSV__", csv_nombre),
                                        encoding="utf-8")
    locales = sum(i["origen"] == "local" for i in items)
    print(f"Galería: {REVISION / html_salida} ({len(items)} imágenes; {locales} locales, "
          f"{len(items) - locales} desde la URL original)")
    print(rev.clase_estudio.value_counts().to_string())


PLANTILLA_HTML = r"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Revisión de imágenes</title>
<style>
:root{--bg:#f6f6f4;--card:#fff;--tx:#1d1d1b;--mut:#6b6b66;--bd:#ddd;--ok:#1f7a4d;--ex:#b3261e;--in:#9a6700}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--card:#22221f;--tx:#ecece8;--mut:#a3a39c;--bd:#3a3a36}}
body{margin:0;font:14px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--tx)}
header{position:sticky;top:0;z-index:2;background:var(--card);border-bottom:1px solid var(--bd);padding:10px 16px;display:flex;gap:12px;flex-wrap:wrap;align-items:center}
header h1{font-size:16px;margin:0 8px 0 0}
select,button,input{font:inherit;padding:5px 8px;border:1px solid var(--bd);border-radius:6px;background:var(--card);color:var(--tx)}
button{cursor:pointer}
main{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:14px;padding:16px}
.card{background:var(--card);border:1px solid var(--bd);border-radius:10px;overflow:hidden;display:flex;flex-direction:column}
.card.ok{outline:3px solid var(--ok)}.card.excluir{outline:3px solid var(--ex)}.card.incierto{outline:3px solid var(--in)}
.card img{width:100%;height:280px;object-fit:contain;background:#000;cursor:zoom-in}
.info{padding:10px;display:grid;gap:3px}
.k{color:var(--mut)}
.motivo{font-size:12px;color:var(--ex);word-break:break-word}
.aviso{font-size:12px;color:var(--in)}
.acc{display:flex;gap:6px;padding:0 10px 10px;flex-wrap:wrap}
.acc button.sel{color:#fff;border-color:transparent}
.acc .b-ok.sel{background:var(--ok)}.acc .b-excluir.sel{background:var(--ex)}.acc .b-incierto.sel{background:var(--in)}
.acc input{flex:1;min-width:120px}
#zoom{position:fixed;inset:0;background:rgba(0,0,0,.9);display:none;align-items:center;justify-content:center;z-index:5}
#zoom img{max-width:96vw;max-height:96vh}
.ayuda{font-size:12px;color:var(--mut)}
</style></head><body>
<header>
 <h1>Revisión de imágenes</h1>
 <label>Clase <select id="fClase"></select></label>
 <label>Mostrar <select id="fEstado"><option value="">todas</option><option value="pend">pendientes</option><option value="ok">ok</option><option value="excluir">excluir</option><option value="incierto">incierto</option></select></label>
 <span id="progreso"></span>
 <button id="exportar">Exportar CSV</button>
 <span class="ayuda">Decide solo problemas visibles. Si dudas del diagnóstico, marca «incierto».</span>
</header>
<main id="grid"></main>
<div id="zoom"><img alt=""></div>
<script>
const DATOS = __DATOS__, MOTIVOS = __MOTIVOS__, CLAVE = '__CLAVE__';
let dec = {};
try { dec = JSON.parse(localStorage.getItem(CLAVE) || '{}'); } catch (e) {}
const guardar = () => { try { localStorage.setItem(CLAVE, JSON.stringify(dec)); } catch (e) {} pintarProgreso(); };
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const clases = [...new Set(DATOS.map(d => d.clase))];
fClase.innerHTML = '<option value="">todas</option>' + clases.map(c => `<option>${esc(c)}</option>`).join('');

function pintarProgreso() {
  const n = DATOS.filter(d => dec[d.md5hash]?.decision).length;
  progreso.textContent = `${n} / ${DATOS.length} revisadas`;
}
function tarjeta(d) {
  const r = dec[d.md5hash] || {};
  const motivos = MOTIVOS.map(m => `<option ${r.motivo_exclusion === m ? 'selected' : ''}>${m}</option>`).join('');
  return `<article class="card ${r.decision || ''}" data-id="${d.md5hash}">
   <img loading="lazy" src="${esc(d.src)}" alt="${esc(d.clase)}">
   <div class="info">
    <div><b>${esc(d.clase)}</b> <span class="k">· ${esc(d.label)} / ${esc(d.subcarpeta)}</span></div>
    <div><span class="k">Fototipo Scale/Centaur:</span> ${esc(d.fst)} · <span class="k">Grupo dup.:</span> ${esc(d.grupo)}</div>
    <div class="motivo">${esc(d.motivo)}</div>
    ${d.avisos ? `<div class="aviso">${esc(d.avisos)}</div>` : ''}
    ${d.reporte ? `<div class="k">Reporte: ${esc(d.reporte)}</div>` : ''}
    ${d.origen !== 'local' ? '<div class="aviso">Imagen cargada desde la URL original (no está en imagenes/)</div>' : ''}
    <div class="k" style="font-size:11px">${d.md5hash}</div>
   </div>
   <div class="acc">
    <button class="b-ok ${r.decision === 'ok' ? 'sel' : ''}" data-d="ok">OK</button>
    <button class="b-excluir ${r.decision === 'excluir' ? 'sel' : ''}" data-d="excluir">Excluir</button>
    <button class="b-incierto ${r.decision === 'incierto' ? 'sel' : ''}" data-d="incierto">Incierto</button>
    <select class="mot" ${r.decision === 'excluir' ? '' : 'hidden'}><option value="">motivo…</option>${motivos}</select>
    <input class="com" placeholder="comentario" value="${esc(r.comentario || '')}">
   </div></article>`;
}
function pintar() {
  const c = fClase.value, e = fEstado.value;
  grid.innerHTML = DATOS.filter(d => (!c || d.clase === c) && (!e || (e === 'pend' ? !dec[d.md5hash]?.decision : dec[d.md5hash]?.decision === e)))
    .map(tarjeta).join('');
  pintarProgreso();
}
grid.addEventListener('click', ev => {
  const card = ev.target.closest('.card'); if (!card) return;
  if (ev.target.tagName === 'IMG') { zoom.querySelector('img').src = ev.target.src; zoom.style.display = 'flex'; return; }
  const d = ev.target.dataset.d; if (!d) return;
  const id = card.dataset.id; dec[id] = {...(dec[id] || {}), decision: d};
  if (d !== 'excluir') delete dec[id].motivo_exclusion;
  card.className = 'card ' + d;
  card.querySelectorAll('.acc button').forEach(b => b.classList.toggle('sel', b.dataset.d === d));
  card.querySelector('.mot').hidden = d !== 'excluir';
  guardar();
});
grid.addEventListener('change', ev => {
  const card = ev.target.closest('.card'); if (!card) return;
  const id = card.dataset.id; dec[id] = dec[id] || {};
  if (ev.target.classList.contains('mot')) dec[id].motivo_exclusion = ev.target.value;
  if (ev.target.classList.contains('com')) dec[id].comentario = ev.target.value;
  guardar();
});
zoom.addEventListener('click', () => zoom.style.display = 'none');
fClase.onchange = fEstado.onchange = pintar;
exportar.onclick = () => {
  const q = s => `"${String(s ?? '').replace(/"/g, '""')}"`;
  const filas = [['md5hash','clase_estudio','motivo_regla','decision','motivo_exclusion','comentario'].join(',')]
    .concat(DATOS.map(d => { const r = dec[d.md5hash] || {};
      return [d.md5hash, d.clase, d.motivo, r.decision, r.motivo_exclusion, r.comentario].map(q).join(','); }));
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob(['﻿' + filas.join('\n')], {type: 'text/csv'}));
  a.download = '__CSV__'; a.click();
};
pintar();
</script></body></html>
"""

if __name__ == "__main__":
    main()
