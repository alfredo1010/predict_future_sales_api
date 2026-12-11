"""Carga del pipeline completo y cálculo de predicciones.

El pipeline (``pipeline_completo.pkl``) asigna los nombres de columna por
posición en su paso ``Mapper``: por eso cada solicitud se reordena según
``feature_names_in_`` antes de predecir (DEC-020 del repositorio de
investigación). Así se aceptan columnas en cualquier orden y columnas
adicionales.
"""

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from app.config import RUTA_IDS

COLUMNAS_SIN_IMPUTAR = {"date_block_num"}


class ServicioModelo:
    """Guarda el pipeline cargado y predice con él."""

    def __init__(self) -> None:
        """Inicializa el servicio sin modelo cargado."""
        self.pipeline: Any = None
        self.columnas: list[str] = []
        self.estimador: str | None = None
        self.error: str | None = None
        self.ids_vistos: dict[str, set[int]] = {}

    @property
    def cargado(self) -> bool:
        """Indica si el modelo está listo para predecir."""
        return self.pipeline is not None

    def cargar(self, ruta: Path) -> None:
        """Carga el pipeline y los IDs vistos en el entrenamiento.

        Si la carga falla, guarda el motivo en ``self.error`` en lugar de
        detener el API, para que ``/health`` lo informe.

        Args:
            ruta: Ruta del archivo ``.pkl`` del pipeline completo.
        """
        try:
            self.pipeline = joblib.load(ruta)
            self.columnas = list(self.pipeline.feature_names_in_)
            self.estimador = type(self.pipeline.steps[-1][1]).__name__
            ids = json.loads(RUTA_IDS.read_text(encoding="utf-8"))
            self.ids_vistos = {
                "shop_id": set(ids["tiendas"]),
                "item_category_id": set(ids["categorias"]),
                "item_id": set(ids["productos"]),
            }
            self.error = None
        except Exception as exc:  # se informa en /health
            self.pipeline = None
            self.error = f"{type(exc).__name__}: {exc}"

    def predecir(self, filas: list[dict[str, Any]]) -> np.ndarray:
        """Predice las unidades (sin recortar) de una lista de filas.

        Args:
            filas: Diccionarios con las columnas del modelo.

        Returns:
            Arreglo con una predicción por fila, en el mismo orden.
        """
        tabla = (
            pd.DataFrame.from_records(filas)
            .reindex(columns=self.columnas)
            .astype("float64")
        )
        return np.asarray(self.pipeline.predict(tabla), dtype="float64")

    def advertencias(self, fila: dict[str, Any]) -> list[str]:
        """Detecta valores imputados e IDs no vistos en el entrenamiento.

        Args:
            fila: Diccionario validado con las columnas del modelo.

        Returns:
            Mensajes de advertencia (lista vacía si no hay ninguno).
        """
        avisos = []
        nulas = [
            c
            for c in self.columnas
            if fila.get(c) is None and c not in COLUMNAS_SIN_IMPUTAR
        ]
        if nulas:
            avisos.append(f"valores imputados (null): {', '.join(nulas)}")
        for columna, vistos in self.ids_vistos.items():
            valor = fila.get(columna)
            if valor is not None and valor not in vistos:
                avisos.append(
                    f"{columna}={valor} no se vio en el entrenamiento"
                )
        return avisos
