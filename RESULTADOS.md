# Resultados

Resultados completos del estudio «Clasificación de patrones cutáneos de porfiria cutánea tarda y condiciones visualmente
similares en imágenes clínicas de Fitzpatrick 17k: fusión tardía de CNN preentrenadas frente a VGG-16».

Este archivo se genera con `scripts/14_generar_resultados_md.py` a partir de los CSV de `resultados/`: ninguna cifra se
escribió a mano. **El modelo no diagnostica la porfiria cutánea tarda (PCT).** No se incluyen imágenes de los conjuntos
de datos.

- **Datos:** 841 imágenes de 5 clases, en 681 grupos de duplicados.
- **Evaluación:** validación cruzada de 5 pliegues. Cada imagen se predice una sola vez, con un modelo que no la vio.
- **Métricas:** exactitud, precisión, recall y F1. En todas, un valor más alto es mejor.
- **IC 95 %:** intervalo de confianza del 95 %. Las diferencias están en puntos porcentuales.

## 1. Hipótesis

La regla se fijó antes de entrenar. H1 queda apoyada si todo el IC es mayor que 0; H2, si todo el IC es mayor que 5.

| Hipótesis | VGG-16 | Fusión tardía | Diferencia | IC 95 % | Decisión |
|---|---|---|---|---|---|
| H1: la fusión supera al VGG-16 en exactitud | 62.8 % | 69.6 % | +6.8 | 3.5 a 10.0 | apoyada |
| H2: la fusión aumenta el F1 de PCT/pseudoporfiria en al menos 5 puntos | 0.482 | 0.636 | +15.4 | 6.7 a 24.3 | apoyada |

**Prueba de McNemar (H1):** los dos modelos aciertan en 457 imágenes; solo la fusión, en 128; solo el
VGG-16, en 71; ninguno, en 185. χ² = 15.8 con corrección de continuidad; p exacto = 6.5e-05.

**Bootstrap (H2):** pareado, 10 000 remuestras de grupos de duplicados.

Fuente: `hipotesis.csv`.

## 2. Los cinco modelos

Entre paréntesis, la desviación estándar de los cinco pliegues.

| Modelo | Exactitud (%) | F1 de PCT/pseudoporfiria | F1 macro |
|---|---|---|---|
| VGG-16 (línea base) | 62.8 (2.7) | 0.482 (0.117) | 0.521 (0.042) |
| **Fusión tardía** | 69.6 (3.7) | 0.636 (0.082) | 0.596 (0.059) |
| ResNet50 sola | 66.5 (5.6) | 0.568 (0.152) | 0.561 (0.081) |
| MobileNetV2 sola | 65.4 (6.9) | 0.592 (0.116) | 0.581 (0.084) |
| InceptionV3 sola | 61.0 (4.0) | 0.504 (0.115) | 0.501 (0.076) |

### Fusión frente a cada red por separado (exploratorio)

| Comparación con | Diferencia de exactitud (IC 95 %) | Diferencia de F1 de PCT/pseudoporfiria (IC 95 %) |
|---|---|---|
| ResNet50 sola | +3.1 (0.5 a 5.6) | +6.9 (0.3 a 13.6) |
| MobileNetV2 sola | +4.2 (1.2 a 7.1) | +4.4 (-2.4 a 11.2) |
| InceptionV3 sola | +8.6 (5.4 a 11.8) | +13.2 (6.1 a 20.6) |

Si el intervalo contiene el 0, la diferencia no es concluyente. Estas comparaciones no corrigen por multiplicidad.

Fuente: `pred_<modelo>_p<pliegue>.csv` y `registro_ejecuciones.csv`.

## 3. Resultados por pliegue

| Pliegue | Semilla | Exactitud VGG-16 (%) | Exactitud fusión (%) | F1 de PCT VGG-16 | F1 de PCT fusión |
|---|---|---|---|---|---|
| 0 | 42 | 63.3 | 72.2 | 0.439 | 0.611 |
| 1 | 43 | 62.5 | 63.1 | 0.293 | 0.512 |
| 2 | 44 | 58.3 | 70.8 | 0.511 | 0.650 |
| 3 | 45 | 64.9 | 70.2 | 0.500 | 0.700 |
| 4 | 46 | 64.9 | 71.4 | 0.610 | 0.718 |

Fuente: `registro_ejecuciones.csv`.

## 4. Precisión, recall y F1 por clase

| Clase | Imágenes | P VGG-16 | R VGG-16 | F1 VGG-16 | P fusión | R fusión | F1 fusión |
|---|---|---|---|---|---|---|---|
| PCT/pseudoporfiria | 109 | 0.462 | 0.505 | 0.482 | 0.708 | 0.578 | 0.636 |
| Fotodermatosis | 304 | 0.681 | 0.668 | 0.674 | 0.692 | 0.770 | 0.729 |
| Liquen plano | 323 | 0.728 | 0.706 | 0.717 | 0.796 | 0.749 | 0.772 |
| Epidermólisis ampollosa | 44 | 0.275 | 0.250 | 0.262 | 0.347 | 0.386 | 0.366 |
| Penfigoide gestacional | 61 | 0.437 | 0.508 | 0.470 | 0.475 | 0.475 | 0.475 |

P: precisión; R: recall.

## 5. Matrices de confusión

Filas: clase real. Columnas: clase predicha.

**VGG-16**

| Clase real | PCT/pseudoporfiria | Fotodermatosis | Liquen plano | Epidermólisis ampollosa | Penfigoide gestacional |
|---|---|---|---|---|---|
| PCT/pseudoporfiria | **55** | 24 | 22 | 4 | 4 |
| Fotodermatosis | 31 | **203** | 44 | 13 | 13 |
| Liquen plano | 24 | 44 | **228** | 9 | 18 |
| Epidermólisis ampollosa | 6 | 14 | 8 | **11** | 5 |
| Penfigoide gestacional | 3 | 13 | 11 | 3 | **31** |

**Fusión tardía**

| Clase real | PCT/pseudoporfiria | Fotodermatosis | Liquen plano | Epidermólisis ampollosa | Penfigoide gestacional |
|---|---|---|---|---|---|
| PCT/pseudoporfiria | **63** | 16 | 19 | 8 | 3 |
| Fotodermatosis | 16 | **234** | 32 | 12 | 10 |
| Liquen plano | 3 | 55 | **242** | 8 | 15 |
| Epidermólisis ampollosa | 4 | 13 | 6 | **17** | 4 |
| Penfigoide gestacional | 3 | 20 | 5 | 4 | **29** |

## 6. Rendimiento por fototipo (exploratorio)

| Fototipo | Imágenes | De PCT/pseudoporfiria | Exactitud VGG-16 (%) | Exactitud fusión (%) | F1 de PCT VGG-16 | F1 de PCT fusión |
|---|---|---|---|---|---|---|
| I-II | 343 | 37 | 58.0 | 64.7 | 0.442 | 0.600 |
| III-IV | 357 | 56 | 64.7 | 71.1 | 0.550 | 0.693 |
| V-VI | 132 | 14 | 71.2 | 78.0 | 0.414 | 0.500 |
| Sin dato | 9 | 2 | 44.4 | 66.7 | 0.000 | 0.667 |

La exactitud más alta está en V-VI, pero en la fusión el F1 de PCT/pseudoporfiria más bajo entre los grupos con fototipo
también está ahí, con muy pocas imágenes de esa clase. El fototipo está asociado a la clase, así que estos valores no permiten
concluir que el modelo sea equitativo.

## 7. Piel sana: prueba fuera de clase (exploratorio)

Ningún modelo tiene una clase «piel sana». La tabla muestra a qué clase envía cada modelo las 137 manos sanas de 11k Hands,
predichas por los modelos de los cinco pliegues (685 predicciones por modelo).

| Modelo | PCT/pseudoporfiria (%) | Fotodermatosis (%) | Liquen plano (%) | Epidermólisis ampollosa (%) | Penfigoide gestacional (%) | PCT según el pliegue (%) | Confianza media |
|---|---|---|---|---|---|---|---|
| VGG-16 | 44.8 | 38.5 | 10.7 | 6.0 | 0.0 | 5.8 a 94.2 | 0.76 |
| Fusión tardía | 1.5 | 97.8 | 0.7 | 0.0 | 0.0 | 0.0 a 4.4 | 0.82 |

Fuente: `sana_pred_<modelo>_p<pliegue>.csv`.

## 8. Errores de la fusión (exploratorio)

La fusión falla en 256 imágenes; en 38 de ellas la confianza es mayor que 0.9. Fuente: `errores_confianza.csv`.

## 9. Curvas de entrenamiento

![Pérdida y exactitud de entrenamiento y validación del VGG-16 y de la fusión tardía](resultados/curvas_entrenamiento.png)

Media de los cinco pliegues hasta la última época común. La separación entre entrenamiento y validación indica sobreajuste.

| Modelo | Épocas entrenadas por pliegue | Época con menor pérdida de validación |
|---|---|---|
| VGG-16 | 33, 28, 29, 24, 18 | 23, 18, 19, 14, 8 |
| Fusión tardía | 19, 21, 18, 19, 15 | 9, 11, 8, 9, 5 |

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
