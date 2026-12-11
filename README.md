# API de predicción — Predict Future Sales

API que estima las **unidades vendidas en un mes** (`item_cnt_month`) por cada
par tienda-producto de la cadena 1C Company (dataset *Predict Future Sales* de
Kaggle). Expone el **pipeline completo** del proyecto 2 (preprocesamiento +
modelo LightGBM) para que la web app del equipo de negocio pueda usarlo.

| Pieza | Repositorio |
|---|---|
| Investigación (proyectos #1 y #2, notebooks y modelo) | [proyecto_predict_future_sales](https://github.com/alfredo1010/proyecto_predict_future_sales) |
| **API de predicción** (este repositorio) | `predict_future_sales_api` — FastAPI, puerto 8000 |
| Web app (dashboard y formulario de predicción) | [predict_future_sales_webapp](https://github.com/alfredo1010/predict_future_sales_webapp) — Streamlit, puerto 8501 |

La web app **no carga el modelo**: siempre pide las predicciones a este API.

---

## Requisitos

- Python **3.12** (64 bits).
- Conda (recomendado) o `venv` + `pip`.
- **Solo macOS:** LightGBM necesita OpenMP. Con conda se instala dentro del
  entorno (`llvm-openmp`, ver abajo); con `venv`, instalarlo con Homebrew:
  `brew install libomp`. En Windows y Linux no hace falta.

## Instalación

**Opción A — conda (recomendada):**

```bash
cd predict_future_sales_api
conda create -n predict_future_sales_api -c conda-forge python=3.12 llvm-openmp
conda activate predict_future_sales_api
pip install -r requirements.txt
```

**Opción B — venv + pip:**

```bash
cd predict_future_sales_api
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Las versiones están fijas en `requirements.txt` y coinciden con las del
entrenamiento del modelo (**scikit-learn 1.9.1, LightGBM 4.7.0, pandas 3.1.1,
numpy 2.5.4**). Con otras versiones el `.pkl` podría no cargar o predecir
distinto.

## Levantar el API

```bash
uvicorn app.main:app --reload      # http://127.0.0.1:8000
```

- Documentación interactiva (Swagger): <http://127.0.0.1:8000/docs>
- El modelo se carga **una sola vez** al iniciar. Si no carga, el API arranca
  igual y `/health` responde `503` con el motivo.

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/health` | Indica que el API está activo y que el modelo se cargó correctamente |
| `POST` | `/predict_one_row` | Predice las ventas mensuales de **un** par tienda-producto |
| `POST` | `/predict_multiple_rows` | Predice las ventas mensuales de **1 a 1,000** pares tienda-producto |

## Formato de entrada

Un objeto JSON plano con las **columnas que espera el pipeline** del proyecto
2, en cualquier orden:

- Todas las columnas obligatorias deben venir en el JSON, **aunque sea con
  `null`**: el pipeline imputa los valores faltantes.
- Las columnas adicionales se ignoran.
- Los números se validan de forma estricta: un texto (incluso `"3"`), un
  booleano, `NaN` o `Infinity` producen un error `422`. Las columnas enteras
  no aceptan decimales (`25.0`).
- El API **no rechaza valores raros** (IDs no vistos, valores fuera de rango):
  los advierte en el log y responde igual. Tampoco valida la coherencia entre
  columnas (por ejemplo, que la categoría sea la del producto); eso le
  corresponde a la web app.

| Columna | Descripción | Tipo | Obligatoria | Valores válidos (rango observado en el entrenamiento) |
|---|---|---|---|---|
| `date_block_num` | Mes a predecir (0 = ene-2013, 33 = oct-2015, 34 = nov-2015). El modelo no lo usa | entero | No | 0 a 34 |
| `shop_id` | ID de la tienda | entero | Sí (acepta `null`) | 2 a 59 (57 tiendas con ventas) |
| `item_id` | ID del producto | entero | Sí (acepta `null`) | 0 a 22,169 |
| `item_category_id` | ID de la categoría del producto (debe ser la del producto) | entero | Sí (acepta `null`) | 0 a 83 |
| `par_lag_1` | Unidades del par tienda-producto 1 mes antes, recortadas a [0, 20] | decimal | Sí (acepta `null`) | 0 a 20 (mediana 0) |
| `par_lag_2` | Unidades del par tienda-producto 2 meses antes, recortadas a [0, 20] | decimal | Sí (acepta `null`) | 0 a 20 (mediana 0) |
| `par_lag_3` | Unidades del par tienda-producto 3 meses antes, recortadas a [0, 20] | decimal | Sí (acepta `null`) | 0 a 20 (mediana 0) |
| `par_lag_12` | Unidades del par tienda-producto 12 meses antes, recortadas a [0, 20] | decimal | Sí (acepta `null`) | 0 a 20 (mediana 0) |
| `item_lag_1` | Promedio de unidades del producto por tienda, 1 mes antes | decimal | Sí (acepta `null`) | 0 a 19.56 (mediana 0.13) |
| `tienda_lag_1` | Promedio de unidades por producto en la tienda, 1 mes antes | decimal | Sí (acepta `null`) | 0.0003 a 1.80 (mediana 0.24) |
| `tienda_lag_12` | Promedio de unidades por producto en la tienda, 12 meses antes | decimal | Sí (acepta `null`) | 0.0003 a 1.53 (mediana 0.24) |
| `categoria_lag_1` | Promedio de unidades por par en la categoría, 1 mes antes | decimal | Sí (acepta `null`) | 0.013 a 19.24 (mediana 0.22) |
| `categoria_lag_12` | Promedio de unidades por par en la categoría, 12 meses antes | decimal | Sí (acepta `null`) | 0.019 a 19.18 (mediana 0.22) |
| `precio_previo` | Precio promedio del producto en su último mes con ventas anterior al mes a predecir | decimal | Sí (acepta `null`) | 0.1 a 36,990 (mediana 299) |
| `meses_desde_primera_venta` | Meses desde la primera venta del producto (solo meses anteriores) | decimal | Sí (acepta `null`) | 1 a 33 (mediana 9) |

Un lag es `null` cuando no hubo registros en ese mes (por ejemplo, un producto
lanzado hace un mes no tiene `par_lag_12`). Las definiciones exactas de cada
variable están en el repositorio de investigación (notebook
`02_feature_exploration` y DEC-015 a DEC-020) y en
[`app/datos/contrato_entrada.json`](app/datos/contrato_entrada.json).

## Ejemplos con `curl`

**Estado del API:**

```bash
curl http://127.0.0.1:8000/health
```

**Un par** (tienda 25, producto 1581, noviembre de 2015):

```bash
curl -X POST http://127.0.0.1:8000/predict_one_row \
  -H "Content-Type: application/json" \
  -d '{"date_block_num": 34, "shop_id": 25, "item_id": 1581,
       "item_category_id": 20, "par_lag_1": 18, "par_lag_2": null,
       "par_lag_3": null, "par_lag_12": null, "item_lag_1": 2.1818,
       "tienda_lag_1": 0.9723, "tienda_lag_12": 0.9804,
       "categoria_lag_1": 1.1414, "categoria_lag_12": 2.4125,
       "precio_previo": 4463.69, "meses_desde_primera_venta": 1}'
```

Respuesta (`200`):

```json
{
  "uuid": "b1ae670c-c69b-42d8-a45a-8de125b2a31d",
  "item_cnt_month": 6.8596,
  "timestamp": "2026-12-09 22:30:35"
}
```

**Varios pares:** un **arreglo JSON** (sin llave contenedora) de 1 a 1,000
objetos con el mismo formato:

```bash
curl -X POST http://127.0.0.1:8000/predict_multiple_rows \
  -H "Content-Type: application/json" \
  -d '[{"shop_id": 25, "item_id": 1581, "item_category_id": 20,
        "par_lag_1": 18, "par_lag_2": null, "par_lag_3": null,
        "par_lag_12": null, "item_lag_1": 2.1818, "tienda_lag_1": 0.9723,
        "tienda_lag_12": 0.9804, "categoria_lag_1": 1.1414,
        "categoria_lag_12": 2.4125, "precio_previo": 4463.69,
        "meses_desde_primera_venta": 1},
       {"shop_id": 25}]'
```

Respuesta (`200`): un resultado por par, **en el mismo orden**. El segundo par
no trae todas las columnas: su predicción es `null` y `error` explica el
motivo, pero el lote no se detiene.

```json
[
  {"fila": 1, "uuid": "1a85c1bc-…", "item_cnt_month": 6.8596,
   "timestamp": "2026-12-09 22:30:35", "error": null},
  {"fila": 2, "uuid": "3b532ea4-…", "item_cnt_month": null,
   "timestamp": "2026-12-09 22:30:35",
   "error": "item_id: falta la columna obligatoria; …"}
]
```

## Respuestas y errores

| Código | Cuándo |
|---|---|
| `200` | Predicción correcta. `item_cnt_month` va **recortado a [0, 20]**, igual que la evaluación de Kaggle y `submission.csv` del proyecto 2 |
| `422` | Falta una columna obligatoria, un número trae texto o el JSON es inválido. El cuerpo trae `detail` con la columna y la causa en español. En `/predict_multiple_rows`, todo el lote responde `422` si el cuerpo no es un arreglo, está vacío o tiene más de 1,000 pares; una fila inválida dentro de un arreglo válido **no** detiene el lote |
| `500` | El modelo generó un valor no numérico o infinito (en un lote, esa fila trae `item_cnt_month: null` y el motivo en `error`) |
| `503` | El modelo no se cargó al iniciar (ver `/health`) |

Ejemplo de `422` (incluye el `uuid` con el que se registró en el log):

```json
{"detail": [{"columna": "shop_id",
             "mensaje": "debe ser un número entero o null (se recibió: 'veinticinco')"}],
 "uuid": "6f1c2d3e-…"}
```

## Registro (logs)

Cada solicitud se guarda en **`logs/api.log`** con su `uuid` (también las
rechazadas con `422`), junto con las advertencias:

- valores imputados (columnas que llegaron en `null`);
- tiendas, categorías o productos **no vistos en el entrenamiento**;
- predicciones **fuera del rango esperado** [0, 20] (se registra el valor
  original y se responde recortado).

```text
2026-12-09 22:30:35 | INFO | b1ae670c-… | /predict_one_row | tienda=25 producto=1581
2026-12-09 22:30:35 | WARNING | b1ae670c-… | valores imputados (null): par_lag_2, par_lag_3, par_lag_12
2026-12-09 22:30:35 | WARNING | bb669f04-… | lote 5e9f5268-… fila 3 | shop_id=99 no se vio en el entrenamiento
```

Las rutas del modelo y del log se pueden cambiar con las variables de entorno
`SALES_MODEL_PATH` y `SALES_API_LOG`.

## El archivo del modelo

`models/pipeline_completo.pkl` (316 KB) **se incluye en el repositorio**: el
API funciona apenas se clona. Es el pipeline completo del proyecto 2
(preprocesamiento + `LGBMRegressor`, RMSE de validación 0.82499), generado por
el notebook `04_model_training_n_tunning.ipynb` del
[repositorio de investigación](https://github.com/alfredo1010/proyecto_predict_future_sales/blob/main/models/pipeline_completo.pkl).
Para regenerarlo, ejecutar ese notebook y copiar el archivo a `models/`.

El `.pkl` guarda la ruta de sus clases propias (`Mapper` y otras), no su
código: por eso este repositorio incluye
`predict_future_sales/transformers.py`, una copia del módulo del repositorio
de investigación con la misma lógica.

**Detalle importante:** el pipeline asigna los nombres de las columnas por
posición. El API **reordena siempre las columnas** según el orden con el que se
entrenó el modelo antes de predecir; por eso el JSON puede traerlas en
cualquier orden.

## Pruebas

```bash
pip install -r requirements-dev.txt
pytest
```

Las 27 pruebas de `tests/test_api.py` verifican, entre otras cosas, que el API
predice **exactamente lo mismo que `submission.csv`** del proyecto 2 en 40
pares reales del mes 34, los errores `422` y `500`, los lotes con filas
inválidas y las advertencias del log.

Estilo: PEP 8 con líneas de 79 caracteres, tipos y *docstrings* estilo Google
(`ruff check .` y `ruff format .`).

## Estructura

```text
predict_future_sales_api/
├── app/
│   ├── main.py              # Endpoints, carga del modelo y manejo de errores
│   ├── config.py            # Rutas, límites y formatos
│   ├── schemas.py           # Formatos de entrada y salida (Pydantic)
│   ├── modelo.py            # Carga del pipeline, orden de columnas y predicción
│   ├── registro.py          # Log en logs/api.log
│   └── datos/               # Contrato de entrada e IDs vistos en el entrenamiento
├── predict_future_sales/
│   └── transformers.py      # Clases propias que necesita el .pkl
├── models/
│   └── pipeline_completo.pkl
├── tests/                   # Pruebas automáticas y ejemplos del mes 34
├── logs/                    # api.log (no se versiona)
├── requirements.txt         # Dependencias con versión fija
└── requirements-dev.txt     # Pruebas y estilo
```
