"""API de predicción de ventas mensuales (Predict Future Sales).

Expone el pipeline completo del proyecto 2 (preprocesamiento + LightGBM).
Se levanta con ``uvicorn app.main:app --reload`` y documenta sus
endpoints en ``/docs``.
"""

import math
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated, Any
from uuid import uuid4

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from app.config import (
    DECIMALES_RESPUESTA,
    FORMATO_FECHA,
    MAX_FILAS,
    RANGO_PREDICCION,
    RUTA_MODELO,
    VERSION_API,
)
from app.modelo import ServicioModelo
from app.registro import configurar_registro
from app.schemas import (
    EJEMPLO_FILA,
    EstadoSalud,
    FilaEntrada,
    RespuestaPrediccion,
    ResultadoFila,
)

registro = configurar_registro()
servicio = ServicioModelo()

MENSAJES_ERROR = {
    "missing": "falta la columna obligatoria",
    "int_type": "debe ser un número entero o null",
    "float_type": "debe ser un número o null",
    "finite_number": "debe ser un número finito (no NaN ni infinito)",
    "model_type": "cada par debe ser un objeto JSON",
    "dict_type": "cada par debe ser un objeto JSON",
    "list_type": "el cuerpo debe ser un arreglo JSON de pares",
    "too_short": "el arreglo debe tener al menos 1 par",
    "too_long": f"el arreglo debe tener como máximo {MAX_FILAS} pares",
    "json_invalid": "el cuerpo no es un JSON válido",
}


@asynccontextmanager
async def ciclo_de_vida(_: FastAPI) -> AsyncIterator[None]:
    """Carga el modelo una sola vez al iniciar el API."""
    servicio.cargar(RUTA_MODELO)
    if servicio.cargado:
        registro.info(
            "API iniciada | modelo %s (%s, %d columnas)",
            RUTA_MODELO.name,
            servicio.estimador,
            len(servicio.columnas),
        )
    else:
        registro.error("API iniciada SIN modelo | %s", servicio.error)
    yield


app = FastAPI(
    title="API de predicción — Predict Future Sales",
    version=VERSION_API,
    description=(
        "Estima las unidades vendidas en un mes (`item_cnt_month`) por "
        "pares tienda-producto con el pipeline del proyecto 2 "
        "(preprocesamiento + LightGBM)."
    ),
    lifespan=ciclo_de_vida,
)


def describir_errores(errores: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Traduce los errores de validación de Pydantic a mensajes en español.

    Args:
        errores: Lista de errores tal como la entrega Pydantic.

    Returns:
        Un diccionario por error con la columna y el mensaje.
    """
    descritos = []
    for error in errores:
        ubicacion = [str(p) for p in error.get("loc", ()) if p != "body"]
        columna = ".".join(ubicacion) or "cuerpo"
        if error.get("type") == "json_invalid":
            columna = "cuerpo"
        mensaje = MENSAJES_ERROR.get(error.get("type", ""), error.get("msg"))
        if error.get("type") in ("int_type", "float_type"):
            mensaje = f"{mensaje} (se recibió: {error.get('input')!r})"
        descritos.append({"columna": columna, "mensaje": mensaje})
    return descritos


@app.exception_handler(RequestValidationError)
async def error_de_validacion(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Responde 422 con la causa en español y lo registra con su ``uuid``.

    La solicitud se rechaza antes de llegar al endpoint, así que el
    ``uuid`` se asigna aquí para que también quede en el log.
    """
    id_solicitud = str(uuid4())
    detalle = describir_errores(list(exc.errors()))
    registro.warning(
        "%s | %s | 422 | %s",
        id_solicitud,
        request.url.path,
        "; ".join(f"{d['columna']}: {d['mensaje']}" for d in detalle),
    )
    return JSONResponse(
        status_code=422, content={"detail": detalle, "uuid": id_solicitud}
    )


def ahora() -> str:
    """Devuelve la fecha y hora actual como ``YYYY-MM-DD HH:MM:SS``."""
    return datetime.now().strftime(FORMATO_FECHA)


def verificar_modelo() -> None:
    """Lanza un error 503 si el modelo no está cargado."""
    if not servicio.cargado:
        raise HTTPException(
            status_code=503,
            detail=f"El modelo no está cargado: {servicio.error}",
        )


def ajustar_prediccion(valor: float, id_solicitud: str) -> float:
    """Recorta la predicción a [0, 20] y advierte si estaba fuera.

    Args:
        valor: Predicción del modelo sin recortar (ya validada finita).
        id_solicitud: UUID de la solicitud, para el log.

    Returns:
        La predicción recortada y redondeada.
    """
    minimo, maximo = RANGO_PREDICCION
    if not minimo <= valor <= maximo:
        registro.warning(
            "%s | predicción fuera del rango esperado: %.4f "
            "(se devuelve recortada a [%g, %g])",
            id_solicitud,
            valor,
            minimo,
            maximo,
        )
    return round(min(max(valor, minimo), maximo), DECIMALES_RESPUESTA)


@app.get("/health", response_model=EstadoSalud)
def salud() -> JSONResponse:
    """Indica que el API está activo y si el modelo se cargó bien."""
    estado = EstadoSalud(
        estado="activo",
        modelo_cargado=servicio.cargado,
        modelo=RUTA_MODELO.name,
        estimador=servicio.estimador,
        columnas_entrada=servicio.columnas,
        version_api=VERSION_API,
        error=servicio.error,
    )
    return JSONResponse(
        status_code=200 if servicio.cargado else 503,
        content=estado.model_dump(),
    )


@app.post(
    "/predict_one_row",
    response_model=RespuestaPrediccion,
    responses={
        422: {"description": "Falta una columna o un valor no es numérico"},
        500: {"description": "El modelo generó un valor no numérico"},
    },
)
def predecir_una_fila(fila: FilaEntrada) -> RespuestaPrediccion:
    """Predice las ventas mensuales de un par tienda-producto."""
    verificar_modelo()
    id_solicitud, momento = str(uuid4()), ahora()
    datos = fila.model_dump()
    registro.info(
        "%s | /predict_one_row | tienda=%s producto=%s",
        id_solicitud,
        datos["shop_id"],
        datos["item_id"],
    )
    for aviso in servicio.advertencias(datos):
        registro.warning("%s | %s", id_solicitud, aviso)

    valor = float(servicio.predecir([datos])[0])
    if not math.isfinite(valor):
        registro.error("%s | 500 | el modelo generó %r", id_solicitud, valor)
        raise HTTPException(
            status_code=500,
            detail="El modelo generó un valor no numérico o infinito.",
        )
    return RespuestaPrediccion(
        uuid=id_solicitud,
        item_cnt_month=ajustar_prediccion(valor, id_solicitud),
        timestamp=momento,
    )


@app.post(
    "/predict_multiple_rows",
    response_model=list[ResultadoFila],
    responses={
        422: {"description": "El cuerpo no es un arreglo de 1 a 1,000 pares"}
    },
)
def predecir_varias_filas(
    filas: Annotated[
        list[Any],
        Body(
            min_length=1,
            max_length=MAX_FILAS,
            examples=[[EJEMPLO_FILA, {**EJEMPLO_FILA, "shop_id": 25}]],
        ),
    ],
) -> list[ResultadoFila]:
    """Predice las ventas mensuales de 1 a 1,000 pares tienda-producto.

    Cada par se valida por separado: una fila inválida devuelve
    ``item_cnt_month: null`` con el motivo en ``error`` y las demás se
    predicen igual. El ``timestamp`` es el mismo para todo el lote.
    """
    verificar_modelo()
    id_lote, momento = str(uuid4()), ahora()
    registro.info(
        "%s | /predict_multiple_rows | %d pares", id_lote, len(filas)
    )
    resultados: list[ResultadoFila] = []
    validas: list[tuple[int, dict[str, Any]]] = []
    for posicion, fila in enumerate(filas):
        id_fila = str(uuid4())
        resultados.append(
            ResultadoFila(
                fila=posicion + 1,
                uuid=id_fila,
                item_cnt_month=None,
                timestamp=momento,
                error=None,
            )
        )
        try:
            datos = FilaEntrada.model_validate(fila).model_dump()
        except ValidationError as exc:
            motivo = "; ".join(
                f"{d['columna']}: {d['mensaje']}"
                for d in describir_errores(list(exc.errors()))
            )
            resultados[-1].error = motivo
            registro.warning(
                "%s | lote %s fila %d inválida | %s",
                id_fila,
                id_lote,
                posicion + 1,
                motivo,
            )
            continue
        for aviso in servicio.advertencias(datos):
            registro.warning(
                "%s | lote %s fila %d | %s",
                id_fila,
                id_lote,
                posicion + 1,
                aviso,
            )
        validas.append((posicion, datos))

    if validas:
        predicciones = servicio.predecir([datos for _, datos in validas])
        for (posicion, _), valor in zip(validas, predicciones, strict=True):
            resultado = resultados[posicion]
            if math.isfinite(valor):
                resultado.item_cnt_month = ajustar_prediccion(
                    float(valor), resultado.uuid
                )
            else:
                resultado.error = (
                    "El modelo generó un valor no numérico o infinito."
                )
                registro.error(
                    "%s | lote %s fila %d | el modelo generó %r",
                    resultado.uuid,
                    id_lote,
                    posicion + 1,
                    valor,
                )
    return resultados
