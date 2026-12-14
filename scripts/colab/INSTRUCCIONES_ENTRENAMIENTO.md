# Cómo correr el entrenamiento en otra computadora

Todo corre en **Google Colab con GPU**. La otra laptop solo necesita un navegador y la cuenta de Google con el Drive.
No hace falta instalar nada.

## Pasos
1. En Google Drive, crea la carpeta `Mi unidad/investigacion-pct/` y sube ahí **este zip sin descomprimir**
   (`paquete_colab_5clases.zip`, unos 85 MB).
2. Descomprime en la laptop solo la carpeta `cuadernos/`. En Colab: **Archivo → Subir cuaderno** →
   `10_vgg16_baseline.ipynb`.
3. **Entorno de ejecución → Cambiar tipo de entorno → GPU (T4)**. Después, **Entorno de ejecución → Ejecutar todas**.
   Colab pide permiso para montar el Drive: acéptalo.
4. Cuando termine, repite con `11_fusion_tardia.ipynb` y después con `12_evaluacion.ipynb`.
5. Los resultados quedan en `Mi unidad/investigacion-pct/resultados/`. Descarga esa carpeta entera y pásala a la
   laptop principal. Lo que más importa:
   - `hipotesis.csv` (H1 y H2 con su decisión);
   - `registro_ejecuciones.csv` y `resumen_metricas.csv`;
   - `pred_*.csv` y `sana_pred_*.csv` (predicciones por imagen);
   - `errores_confianza.csv`, `piel_sana_fuera_de_clase.csv` y `matrices_confusion.png`;
   - `modelo_*.keras` de VGG-16 y de la fusión (pesan; son opcionales para el informe).

Usa la misma cuenta de Google en los tres cuadernos: el 12 lee lo que guardaron el 10 y el 11.

## Alternativa: Jupyter Notebook local (sin Colab)
Los mismos cuadernos corren en Jupyter. La primera celda detecta si está en Colab y, si no, busca el zip en la carpeta
del cuaderno.
1. Instala Python 3.11 o 3.12 (TensorFlow todavía no siempre soporta la versión más nueva).
2. En una terminal, dentro de una carpeta nueva, por ejemplo `entrenamiento-pct`:
   ```
   python -m venv .venv
   .venv\Scripts\activate          (en Mac/Linux: source .venv/bin/activate)
   pip install tensorflow pandas scikit-learn scipy matplotlib pillow notebook
   ```
3. Pon en esa misma carpeta el zip **sin descomprimir** y los tres `.ipynb` de `cuadernos/`, sueltos al lado del zip:
   ```
   entrenamiento-pct/
     paquete_colab_5clases.zip
     10_vgg16_baseline.ipynb
     11_fusion_tardia.ipynb
     12_evaluacion.ipynb
   ```
4. `jupyter notebook`. Abre el 10 y usa **Kernel → Restart & Run All**. Luego el 11, y luego el 12.
5. Los resultados quedan en `entrenamiento-pct/resultados/`.

**Tiempo:** en Windows, TensorFlow usa solo la CPU, salvo con WSL2 y una GPU NVIDIA. En CPU, el entrenamiento
definitivo tardaría más de un día. En Jupyter local conviene solo la prueba rápida (`PILOTO = True`).

## Qué corre
Validación cruzada de 5 pliegues: cada modelo se entrena 5 veces, una por pliegue, con una semilla fijada de antemano.
`pct_colab.py` trae `PILOTO = False`, que es el modo **definitivo**: 5 pliegues y ablación (cada red sola).
- Para una prueba rápida de que todo funciona, cambia a `PILOTO = True` en `pct_colab.py` dentro del zip: corre 1
  pliegue, sin ablación, y sus resultados son solo preliminares. Borra después la carpeta `resultados/` y vuelve a
  `PILOTO = False`.
- **Si Colab se desconecta, vuelve a «Ejecutar todas»:** los pliegues que ya terminaron no se repiten.

## Tiempo aproximado (GPU T4 gratuita de Colab)
Es una estimación: son 841 imágenes (unas 505 de entrenamiento por pliegue), las redes van congeladas y la parada
temprana tiene paciencia 10. El número real de épocas depende de cuándo se detenga.

| Paso | Definitivo (5 pliegues) |
|---|---|
| Subir el zip y montar el Drive | 5–10 min |
| 10 · VGG-16 | 25–45 min |
| 11 · Fusión tardía | 40–75 min |
| 11 · Ablación (3 redes × 5 pliegues) | 50–90 min |
| 12 · Evaluación | 1–3 min |
| **Total** | **≈ 2–4 h** |

- La primera vez se descargan los pesos de ImageNet, unos 250 MB en total. Eso suma 1 o 2 minutos.
- Colab gratis se desconecta si la pestaña queda inactiva unos 90 minutos, o si se acaba la cuota diaria de GPU.
  Deja la pestaña abierta. Puedes repartirlo en dos días: el cuaderno 10 un día y el 11 otro.
- El cuaderno 12 solo se corre cuando el 10 y el 11 terminaron sus 5 pliegues; si falta alguno, avisa y se detiene.
- **Sin GPU**, en la CPU de una laptop, sería entre 10 y 30 veces más lento: tardaría más de un día. No se recomienda.

## Si algo falla
- «No such file … paquete_colab_5clases.zip»: el zip no está en `Mi unidad/investigacion-pct/`, o cambió de nombre.
- «GPU: []» en la segunda celda: no se activó la GPU (paso 3).
- El 12 dice que faltan predicciones o pliegues: corre antes el 10 y el 11 completos, con la misma cuenta.
- Si en `resultados/` quedaron archivos de una prueba anterior (`pred_*_s42.csv`), bórralos antes de empezar.
