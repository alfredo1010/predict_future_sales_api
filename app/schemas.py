"""Formatos de entrada y salida del API (modelos de Pydantic).

Las columnas de entrada son las mismas que espera el pipeline del
proyecto 2 (``pipeline_completo.pkl``). Todas aceptan ``null`` (el
pipeline imputa) y todas son obligatorias salvo ``date_block_num``, que
el modelo no usa. Los números se validan en modo estricto: un texto,
incluso ``"3"``, produce un error 422.
"""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

Entero = Annotated[int | None, Field(strict=True)]
Decimal = Annotated[float | None, Field(strict=True, allow_inf_nan=False)]

EJEMPLO_FILA = {
    "date_block_num": 34,
    "shop_id": 25,
    "item_id": 1581,
    "item_category_id": 20,
    "par_lag_1": 18,
    "par_lag_2": None,
    "par_lag_3": None,
    "par_lag_12": None,
    "item_lag_1": 2.1818,
    "tienda_lag_1": 0.9723,
    "tienda_lag_12": 0.9804,
    "categoria_lag_1": 1.1414,
    "categoria_lag_12": 2.4125,
    "precio_previo": 4463.69,
    "meses_desde_primera_venta": 1,
}


class FilaEntrada(BaseModel):
    """Un par tienda-producto con las variables del modelo."""

    model_config = ConfigDict(
        extra="ignore", json_schema_extra={"examples": [EJEMPLO_FILA]}
    )

    date_block_num: Entero = Field(
        default=None,
        description="Mes a predecir (34 = nov-2015). Opcional: no se usa.",
    )
    shop_id: Entero = Field(description="ID de la tienda.")
    item_id: Entero = Field(description="ID del producto.")
    item_category_id: Entero = Field(
        description="ID de la categoría del producto."
    )
    par_lag_1: Decimal = Field(
        description="Unidades del par 1 mes antes, recortadas a [0, 20]."
    )
    par_lag_2: Decimal = Field(
        description="Unidades del par 2 meses antes, recortadas a [0, 20]."
    )
    par_lag_3: Decimal = Field(
        description="Unidades del par 3 meses antes, recortadas a [0, 20]."
    )
    par_lag_12: Decimal = Field(
        description="Unidades del par 12 meses antes, recortadas a [0, 20]."
    )
    item_lag_1: Decimal = Field(
        description="Promedio de unidades del producto por tienda, 1 mes."
    )
    tienda_lag_1: Decimal = Field(
        description="Promedio de unidades por producto en la tienda, 1 mes."
    )
    tienda_lag_12: Decimal = Field(
        description="Promedio de unidades por producto en la tienda, 12 m."
    )
    categoria_lag_1: Decimal = Field(
        description="Promedio de unidades por par en la categoría, 1 mes."
    )
    categoria_lag_12: Decimal = Field(
        description="Promedio de unidades por par en la categoría, 12 m."
    )
    precio_previo: Decimal = Field(
        description="Precio promedio del producto en su último mes previo."
    )
    meses_desde_primera_venta: Decimal = Field(
        description="Meses desde la primera venta del producto."
    )


class RespuestaPrediccion(BaseModel):
    """Respuesta de ``/predict_one_row``."""

    uuid: str = Field(description="Identificador único de la solicitud.")
    item_cnt_month: float = Field(
        description="Unidades estimadas del mes, en el rango [0, 20]."
    )
    timestamp: str = Field(
        description="Fecha y hora de la solicitud (YYYY-MM-DD HH:MM:SS)."
    )


class ResultadoFila(BaseModel):
    """Resultado de un par en ``/predict_multiple_rows``."""

    fila: int = Field(description="Posición del par en la entrada (1, 2…).")
    uuid: str = Field(description="Identificador único de esta fila.")
    item_cnt_month: float | None = Field(
        description="Unidades estimadas, o null si la fila falló."
    )
    timestamp: str = Field(description="Fecha y hora del lote completo.")
    error: str | None = Field(
        description="Motivo del fallo, o null si se predijo bien."
    )


class EstadoSalud(BaseModel):
    """Respuesta de ``/health``."""

    estado: str = Field(description="'activo' si el API responde.")
    modelo_cargado: bool = Field(description="Si el modelo está listo.")
    modelo: str = Field(description="Archivo del modelo.")
    estimador: str | None = Field(description="Tipo de modelo cargado.")
    columnas_entrada: list[str] = Field(
        description="Columnas que espera el modelo, en su orden."
    )
    version_api: str = Field(description="Versión del API.")
    error: str | None = Field(
        default=None, description="Motivo si el modelo no cargó."
    )
