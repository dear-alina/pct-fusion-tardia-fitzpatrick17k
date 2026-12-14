# Ficha de datos: subconjunto de 5 clases de Fitzpatrick 17k

Describe el conjunto definitivo del estudio: 841 imágenes de 5 clases (`conjunto_5clases_v2.csv`) y 137 manos sanas
(`piel_sana_v1.csv`). Aquí solo hay identificadores y etiquetas, no imágenes.

## Origen
- Imágenes y etiquetas: Fitzpatrick 17k (Groh et al., 2021), licencia CC BY-NC-SA 3.0. Proceden de dos atlas en línea,
  DermaAmin y Atlas Dermatológico.
- Calidad: anotaciones de CleanPatrick (Gröger et al., CC BY-NC 4.0) y puntuaciones de SelfClean (Gröger et al., 2024).
- La clase sale de la etiqueta original y de la subcarpeta de la URL del atlas (reglas en `mapa_clases.csv`).

## Limitaciones
- Sin validación dermatológica, de laboratorio ni de biopsia: los diagnósticos son los de los atlas.
- El fototipo se estimó a partir de la imagen.
- Las clases pequeñas dan estimaciones poco precisas.
- Las imágenes no representan a la población peruana.

## Conjunto de 5 clases (v2, 5-12-2026)

Generado con `scripts/08_cortes_selfclean.py` y `scripts/09_conjunto_5clases.py` → `datos_derivados/conjunto_5clases_v2.csv`.
Revisión completa. La hizo un asistente de IA (Claude) el 5-12-2026, antes de entrenar y sin ver predicciones. Juzgó solo la validez de la imagen, no el diagnóstico: se conserva la etiqueta de Fitzpatrick17k. Las imágenes que marcan las dos fuentes quedaron fuera sin revisar.

### Limpieza (ambas fuentes)
- Base: 1011 imágenes con las que se corrió SelfClean (las no excluidas por las reglas de CleanPatrick y del atlas).
- Fuera de tema: 97 quitadas automáticamente (score off-topic de SelfClean < 0.87).
  Nota: en la revisión del conjunto binario, el top 12 de off-topic eran casi todas imágenes válidas; el corte pudo quitar
  imágenes válidas, y se declara como limitación.
- Revisión manual: 461 imágenes marcadas por las reglas/CleanPatrick o por el
  ranking de error de etiqueta de SelfClean (< 0.34). Decisiones: ok 389, incierto 37, excluir 35.
- Exclusiones propagadas a casi-duplicados: 1.
- Pseudoporfiria se fusiona con PCT (`PCT_pseudoporfiria`).

### Pliegues de la validación cruzada (estratificados y agrupados por duplicados, semilla 42)
| clase | 0 | 1 | 2 | 3 | 4 | total |
|---|---|---|---|---|---|---|
| PCT_pseudoporfiria | 21 | 22 | 22 | 22 | 22 | 109 |
| epidermolisis_ampollosa | 9 | 9 | 8 | 9 | 9 | 44 |
| fotodermatosis | 61 | 60 | 61 | 61 | 61 | 304 |
| liquen_plano | 65 | 65 | 65 | 64 | 64 | 323 |
| penfigoide_gestacional | 13 | 12 | 12 | 12 | 12 | 61 |
| total | 169 | 168 | 168 | 168 | 168 | 841 |

Fitzpatrick17k no trae identificador de paciente. Los grupos de duplicados juntan copias y recortes de una misma
foto, pero dos fotos distintas del mismo paciente pueden caer en pliegues distintos. Esto afecta por igual a los dos
modelos que se comparan, y se declara como amenaza a la validez interna.

### Fototipo (descriptivo; FST de Fitzpatrick 17k)
| clase | I-II | III-IV | V-VI | desc. |
|---|---|---|---|---|
| PCT_pseudoporfiria | 37 | 56 | 14 | 2 |
| epidermolisis_ampollosa | 23 | 14 | 7 | 0 |
| fotodermatosis | 168 | 117 | 17 | 2 |
| liquen_plano | 75 | 151 | 92 | 5 |
| penfigoide_gestacional | 40 | 19 | 2 | 0 |

## Piel sana: prueba fuera de clase (v1)

Generado con `scripts/11_piel_sana.py` → `datos_derivados/piel_sana_v1.csv`.

- Fuente: 11k Hands (Afifi, 2019), «free for reasonable academic fair use». **No se entrena con estas imágenes.**
- Dorso de la mano, sin accesorios, esmalte ni irregularidades; 1 imagen(es) por persona (semilla 42).
- 137 imágenes de 137 personas. Ningún md5 coincide con el conjunto de 5 clases.
- Revisión visual del 5-12-2026 (asistente de IA, Claude): 12 imágenes excluidas por esmalte, accesorios,
  marcas en la piel o foto movida (`revision/exclusion_piel_sana.csv`).
- El fototipo es **aproximado** desde el color de piel visual de 11k Hands (very fair→I, fair→II, medium→IV,
  dark→VI). No es un FST medido.
- No hay piel latinoamericana ni andina: no existe un dataset público de piel sana con esa población.

| Grupo | Color de piel (11k Hands) | Personas | Imágenes |
|---|---|---|---|
| I-II | fair | 44 | 44 |
| I-II | very fair | 4 | 4 |
| III-IV | medium | 78 | 78 |
| V-VI | dark | 11 | 11 |

## Variables de confusión del conjunto de 5 clases

Generado con `scripts/12_confusion.py`. Χ² de independencia y V de Cramér
(0 = independencia; de 0.1 a 0.3, asociación pequeña a moderada; ≥ 0.3, moderada o fuerte).

- **Clase × grupo de fototipo:** χ² = 119.4, gl = 8, p = 4.4e-22, V de Cramér = 0.27.
- **Clase × marca «SFS»:** χ² = 115.7, gl = 4, p = 4.5e-24, V de Cramér = 0.37.

| clase | I-II | III-IV | V-VI |
|---|---|---|---|
| PCT_pseudoporfiria | 37 | 56 | 14 |
| epidermolisis_ampollosa | 23 | 14 | 7 |
| fotodermatosis | 168 | 117 | 17 |
| liquen_plano | 75 | 151 | 92 |
| penfigoide_gestacional | 40 | 19 | 2 |

| clase | sin_sfs | con_sfs |
|---|---|---|
| PCT_pseudoporfiria | 98 | 11 |
| epidermolisis_ampollosa | 44 | 0 |
| fotodermatosis | 259 | 45 |
| liquen_plano | 188 | 135 |
| penfigoide_gestacional | 60 | 1 |

La clase y el fototipo están asociados: el modelo podría usar el tono de piel como atajo. Por eso el F1 por fototipo se reporta como análisis descriptivo y la asociación se declara como amenaza a la validez interna.
La marca «SFS» se detecta con la plantilla y el umbral de `07_marca_agua.py` (columna en `marca_sfs_5clases.csv`).
Revisión visual (4-12-2026): 8 de 8 imágenes de liquen plano marcadas tienen la marca de verdad. En la revisión
del 5-12-2026 la marca se vio también en imágenes de PCT, fotodermatosis y penfigoide gestacional.

**Mitigación:** la marca siempre empieza por debajo del 86.8 % de la altura. `scripts/10_paquete_colab.py` recorta el
mismo 15 % inferior de **todas** las imágenes, de todas las clases y también de la piel sana, antes de entrenar. En el
paquete recortado, el detector no encuentra la marca en ninguna esquina.
