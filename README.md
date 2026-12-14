# Fusión tardía de CNN preentrenadas frente a VGG-16 para patrones cutáneos de porfiria cutánea tarda

Código, listas de imágenes y resultados del artículo «Clasificación de patrones cutáneos de porfiria cutánea tarda y
condiciones visualmente similares en imágenes clínicas de Fitzpatrick 17k: fusión tardía de CNN preentrenadas frente a
VGG-16» (curso IS-481, Universidad Nacional de San Cristóbal de Huamanga, 2026).

**El modelo no diagnostica la porfiria cutánea tarda.** Identifica patrones visuales compatibles, como apoyo a la
sospecha clínica; el diagnóstico se confirma en el laboratorio.

## Resultado principal

Validación cruzada de 5 pliegues sobre 841 imágenes y 5 clases (predicciones fuera de pliegue).

| | VGG-16 | Fusión tardía | Diferencia (IC 95 %) |
|---|---|---|---|
| Exactitud | 62.8 % | 69.6 % | +6.8 puntos (3.5 a 10.0); McNemar p < 0.001 |
| F1 de PCT/pseudoporfiria | 0.482 | 0.636 | +15.4 puntos (6.7 a 24.3) |

**Todos los resultados, con tablas y curvas: [RESULTADOS.md](RESULTADOS.md).**

## Este repositorio no contiene imágenes de los conjuntos de datos

Los conjuntos de datos son de terceros y **no se redistribuyen aquí**. Hay que obtenerlos de sus autores:

| Conjunto | Uso en el estudio | Dónde obtenerlo | Licencia |
|---|---|---|---|
| Fitzpatrick 17k (Groh et al., 2021) | Las 841 imágenes de las 5 clases | https://github.com/mattgroh/fitzpatrick17k | CC BY-NC-SA 3.0 |
| CleanPatrick (Gröger et al., 2025) | Anotaciones para depurar | arXiv:2505.11034 | CC BY-NC 4.0 |
| SelfClean (Gröger et al., 2024) | Detección de imágenes fuera de tema, duplicados y errores de etiqueta | https://github.com/Digital-Dermatology/SelfClean | Ver el repositorio |
| 11k Hands (Afifi, 2019) | 137 manos sanas, solo para prueba fuera de clase | https://sites.google.com/view/11khands | Uso académico razonable, según sus autores |

Lo que sí se incluye son **listas de identificadores** (el `md5hash` de Fitzpatrick 17k o el nombre de archivo de
11k Hands) con la clase, el pliegue y las decisiones de depuración. Con esas listas y los conjuntos originales se
reconstruye exactamente el subconjunto usado.

## Contenido

```
scripts/                 Preparación de datos (00 a 12), verificación (13) y tablas de resultados (14)
scripts/colab/           Entrenamiento y evaluación en Google Colab (cuadernos 10, 11 y 12 y pct_colab.py)
datos_derivados/         Listas de imágenes y ficha de datos (sin imágenes)
revision/                Decisiones de la revisión de imágenes y pares de duplicados
resultados/              Salidas del entrenamiento definitivo (CSV, matrices de confusión y curvas)
```

Archivos clave:
- `RESULTADOS.md`: resultados completos, generados desde los CSV.
- `datos_derivados/conjunto_5clases_v2.csv`: las 841 imágenes, con clase, pliegue (0 a 4) y grupo de duplicados.
- `datos_derivados/piel_sana_v1.csv`: las 137 manos sanas de 11k Hands y su fototipo aproximado.
- `datos_derivados/FICHA_DATOS.md`: cómo se construyó el subconjunto y sus variables de confusión.
- `resultados/hipotesis.csv`: las dos pruebas de hipótesis con su decisión.
- `resultados/pred_<modelo>_p<k>.csv`: probabilidades y predicción por imagen, modelo y pliegue.

## Cómo reproducir

1. Instalar Python 3 y las dependencias: `pip install -r requirements.txt`.
2. Descargar Fitzpatrick 17k y 11k Hands de sus fuentes y colocarlos como indican `scripts/comun.py` y
   `scripts/11_piel_sana.py`.
3. Reconstruir el subconjunto y el paquete para Colab:
   ```bash
   python scripts/09_conjunto_5clases.py
   python scripts/11_piel_sana.py
   python scripts/12_confusion.py
   python scripts/10_paquete_colab.py
   ```
4. Entrenar en Google Colab con GPU siguiendo `scripts/colab/INSTRUCCIONES_ENTRENAMIENTO.md` (cuadernos 10, 11 y 12,
   en ese orden). El entrenamiento definitivo tardó unas 2 h 48 min en una GPU T4.
5. Verificar las cifras del artículo a partir de las predicciones, sin entrenar:
   ```bash
   python scripts/13_verificacion_resultados.py resultados
   python scripts/14_generar_resultados_md.py   # vuelve a crear RESULTADOS.md
   ```

## Método en breve

- Clases: PCT/pseudoporfiria (109), fotodermatosis (304), liquen plano (323), epidermólisis ampollosa (44) y
  penfigoide gestacional (61).
- Modelos: VGG-16 (línea base) y fusión tardía de ResNet50, MobileNetV2 e InceptionV3, todos preentrenados en ImageNet
  y congelados, con la misma cabeza (densa de 256, abandono de 0.3 y softmax de 5).
- Partición: validación cruzada de 5 pliegues, estratificada y agrupada para que los duplicados no pasen del
  entrenamiento a la prueba; semillas 42 a 46.
- Pruebas: McNemar para la exactitud y bootstrap pareado por grupos (10 000 remuestreos) para el F1 de
  PCT/pseudoporfiria, con una regla de decisión fijada antes de entrenar.
- Se recorta el 15 % inferior de todas las imágenes para quitar una marca de agua asociada a la clase.

## Limitaciones

Las etiquetas vienen de atlas en línea y no están confirmadas por laboratorio; las imágenes no representan a la
población peruana; las clases pequeñas dan estimaciones poco precisas; y el modelo no se validó con dermatólogos.
El detalle está en el artículo.

## Licencia y uso

- Código de `scripts/`: licencia MIT (ver [LICENSE](LICENSE)). No cubre los datos ni las listas derivadas.
- Las listas de `datos_derivados/` y `revision/` derivan de Fitzpatrick 17k y CleanPatrick y heredan sus condiciones:
  uso no comercial y la misma licencia (CC BY-NC-SA).
- Se usó un asistente de IA generativa (Claude, de Anthropic) para escribir y probar el código y para una revisión de
  validez de las imágenes; la declaración completa está en el artículo.

## Cómo citar

Arango Silva, A. K. (2026). *Clasificación de patrones cutáneos de porfiria cutánea tarda y condiciones visualmente
similares en imágenes clínicas de Fitzpatrick 17k: fusión tardía de CNN preentrenadas frente a VGG-16*. Universidad
Nacional de San Cristóbal de Huamanga.
