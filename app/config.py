"""Configuración del API: rutas, límites y formatos.

Las rutas del modelo y del log se pueden cambiar con las variables de
entorno ``SALES_MODEL_PATH`` y ``SALES_API_LOG``.
"""

import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]

RUTA_MODELO = Path(
    os.environ.get(
        "SALES_MODEL_PATH", RAIZ / "models" / "pipeline_completo.pkl"
    )
)
RUTA_CONTRATO = RAIZ / "app" / "datos" / "contrato_entrada.json"
RUTA_IDS = RAIZ / "app" / "datos" / "ids_entrenamiento.json"
RUTA_LOG = Path(os.environ.get("SALES_API_LOG", RAIZ / "logs" / "api.log"))

VERSION_API = "1.0.0"
MAX_FILAS = 1000
RANGO_PREDICCION = (0.0, 20.0)
DECIMALES_RESPUESTA = 4
FORMATO_FECHA = "%Y-%m-%d %H:%M:%S"
