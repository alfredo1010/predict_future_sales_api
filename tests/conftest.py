"""Configuración común de las pruebas.

Las pruebas escriben el log en una carpeta temporal para no mezclarlo con
``logs/api.log``. La variable de entorno se define antes de importar el API.
"""

import json
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

CARPETA_LOG = Path(tempfile.mkdtemp(prefix="api_log_"))
os.environ["SALES_API_LOG"] = str(CARPETA_LOG / "api.log")

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

DATOS = Path(__file__).parent / "datos" / "ejemplos_mes34.json"


@pytest.fixture(scope="session")
def cliente() -> Iterator[TestClient]:
    """Cliente del API con el modelo cargado (ejecuta el arranque)."""
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def ejemplos() -> list[dict]:
    """Pares reales del mes 34 con su predicción en ``submission.csv``."""
    return json.loads(DATOS.read_text(encoding="utf-8"))["ejemplos"]


@pytest.fixture
def ruta_log() -> Path:
    """Ruta del log que usan las pruebas."""
    return CARPETA_LOG / "api.log"
