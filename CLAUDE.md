# CLAUDE.md — API de predicción (Proyecto #3, Predict Future Sales)

Contexto para Claude Code. Este repositorio es la **pieza 2** del proyecto 3: el API que expone el modelo
del proyecto 2. El enunciado completo del proyecto 3 (API, web app, video y entregables) y el plan por fases
están en el `CLAUDE.md` del repositorio de investigación (`../predict-future-sales/CLAUDE.md`, secciones 7 y 8).

| Pieza | Carpeta local | Estado |
|---|---|---|
| Investigación (proyectos #1 y #2) | `../predict-future-sales` | Terminado (`main` en `aca8b8e`) |
| **API (este repo)** | `../predict_future_sales_api` | Fase 1 terminada, **solo local** |
| Web app | `../predict_future_sales_webapp` | Pendiente (fases 2 y 3) |

## Reglas de trabajo
- Responsable: **Alfredo Catú** (alfredo.mux@galileo.edu, GitHub `alfredo1010`). Trabaja solo el proyecto 3.
- Se trabaja **por fases**; no empezar la siguiente sin que Alfredo lo indique. Explicar el plan antes de crear
  o ejecutar cosas grandes.
- **Todo local** hasta que se acuerde subirlo: no crear el repositorio en GitHub ni hacer push sin permiso.
  Repositorio público en la cuenta `alfredo1010` cuando se publique. Commits con el nombre de Alfredo.
- Convenciones del enunciado: código, comentarios, mensajes y commits en **español**; **PEP 8 con líneas de 79
  caracteres** (`ruff check .` y `ruff format .`, config en `pyproject.toml`); **tipos** en parámetros y
  retornos; *docstrings* **estilo Google**; dependencias con **versión fija**; commits pequeños, título corto y viñetas.
- Entorno: conda `predict_future_sales_api` (Python 3.12.16 + `llvm-openmp`), `pip install -r requirements-dev.txt`.
- Antes de dar algo por terminado: `pytest` (27 pruebas) y `ruff check .`.

## Enunciado de esta pieza (Proyecto #3, punto 1)
- a. Repositorio **independiente** (`predict_future_sales_api`) con git, publicado en GitHub, con `.gitignore`
  (entorno virtual, logs, etc.).
- b. Entorno (conda o venv) y `requirements.txt` con **versiones fijas**; scikit-learn y las demás librerías del
  pipeline deben coincidir con las del entrenamiento.
- c. **FastAPI, Uvicorn y Pydantic**. El pipeline completo se carga **una sola vez** al iniciar. Se levanta con
  `uvicorn app.main:app --reload` (http://127.0.0.1:8000) y Swagger en `/docs`.
- d. Endpoints: `POST /predict_one_row` (un par), `POST /predict_multiple_rows` (1 a 1,000 pares), `GET /health`
  (API activo y modelo cargado).
- e. Entrada: JSON plano con los **mismos nombres de columna que espera el pipeline**; obligatorias aunque sea con
  `null`; columnas adicionales se ignoran. El README documenta una tabla con nombre, descripción, tipo y valores válidos.
- f. Respuesta de `/predict_one_row` (200): `{"uuid", "item_cnt_month", "timestamp": "YYYY-MM-DD HH:MM:SS"}`.
- g. `/predict_multiple_rows`: **arreglo JSON** sin llave contenedora, 1 a 1,000 pares; lista con un resultado por par,
  **en el mismo orden**, con `error` en `null` o el motivo; **una fila inválida no detiene el lote** (esa fila trae
  `item_cnt_month: null`); el `timestamp` es el mismo para todo el lote; `422` para todo el lote si el cuerpo no es un
  arreglo, está vacío o tiene más de 1,000 pares.
- h. Errores: `422` si falta una columna obligatoria o una numérica trae texto (cuerpo con `detail`); `500` si el modelo
  genera un valor no numérico o infinito.
- i. Logs en `logs/api.log`: cada solicitud con su `uuid` y advertencias (categorías o IDs no vistos, valores
  imputados, predicciones fuera de rango). **No rechazar** valores raros; no validar coherencia entre columnas (eso es
  de la web app).
- j. README con instrucciones para levantar el API, ejemplo de `curl` y cómo obtener el archivo del modelo.

## Decisiones (acordadas con Alfredo)
1. **El `.pkl` se incluye** en `models/` (316 KB). Es `pipeline_completo.pkl` del proyecto 2 (LightGBM, RMSE 0.82499).
2. **Entorno conda propio** (`predict_future_sales_api`) con `llvm-openmp`: en macOS LightGBM necesita OpenMP.
   El README explica también `venv` (+ `brew install libomp` en Mac).
3. **La predicción se devuelve recortada a [0, 20]** (como `submission.csv`); el valor original fuera de rango se
   registra como advertencia en el log.
4. **Números estrictos:** texto (incluso `"3"`), booleanos, `NaN`/`Infinity` → `422`; columnas enteras no aceptan
   `25.0`. `null` sí se acepta en todas.
5. Versiones del modelo fijadas a las del entrenamiento: **scikit-learn 1.9.1, LightGBM 4.7.0, pandas 3.1.1,
   numpy 2.5.4, scipy 1.18.1, joblib 1.6.0**.

## Detalles técnicos que no hay que romper
- **Orden de columnas:** el paso `Mapper` del pipeline asigna nombres por posición. `ServicioModelo.predecir()`
  reordena con `reindex(columns=feature_names_in_)` y convierte a `float64`. Sin eso, columnas extra/faltantes o en
  otro orden fallan o, peor, quedan mal nombradas (DEC-020 del repositorio de investigación).
- **`predict_future_sales/transformers.py`** es una copia del módulo de investigación (misma lógica, solo docstrings y
  tipos): el `.pkl` guarda la ruta `predict_future_sales.transformers`. No renombrar ni mover.
- `date_block_num` es opcional (el pipeline lo descarta); todas las demás columnas son obligatorias pero aceptan `null`.
- `app/datos/contrato_entrada.json` y `app/datos/ids_entrenamiento.json` se generaron desde el repositorio de
  investigación (`python -m predict_future_sales.exportar_proyecto3` y los IDs con ventas en los meses 0-33).
- `tests/datos/ejemplos_mes34.json`: 40 pares reales del mes 34 con su predicción en `submission.csv`; las pruebas
  exigen diferencia ≤ 1e-4.
- Los errores de validación se traducen al español en `describir_errores()` (`app/main.py`).
- En `/predict_multiple_rows`, un valor no numérico del modelo marca **esa fila** con `error` (no responde 500 al lote).
- Las solicitudes rechazadas con `422` también reciben un `uuid` (en el log y en la respuesta, junto a `detail`).

## Estado — Fase 1 (API): ✅ terminada en local (2026-12-09), sin commits ni GitHub
- Endpoints, errores 422/500/503, logs y README completos. 27 pruebas en verde (`pytest`), `ruff` sin errores.
- Verificado con `uvicorn`: `/health`, `/docs`, una fila (6.8596 = `submission.csv`), lote con fila inválida, lote vacío.
- Pendiente para la entrega: crear el repositorio en GitHub (público, `alfredo1010`), primer commit y push, cuando
  Alfredo lo autorice.
