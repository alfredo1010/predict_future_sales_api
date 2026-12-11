"""Pruebas del API de predicción (requisitos 1.c a 1.i del enunciado)."""

import math
import re
import uuid

import numpy as np
import pytest

from app.main import servicio

COLUMNAS_EXTRA = {"ID", "esperado"}
FORMATO_TS = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")


def entrada(ejemplo: dict) -> dict:
    """Quita del ejemplo las columnas de referencia (ID y esperado)."""
    return {k: v for k, v in ejemplo.items() if k not in COLUMNAS_EXTRA}


# ---------------------------------------------------------------- /health
def test_health_modelo_cargado(cliente):
    r = cliente.get("/health")
    assert r.status_code == 200
    cuerpo = r.json()
    assert cuerpo["estado"] == "activo"
    assert cuerpo["modelo_cargado"] is True
    assert cuerpo["estimador"] == "LGBMRegressor"
    assert len(cuerpo["columnas_entrada"]) == 15


def test_health_sin_modelo_responde_503(cliente, monkeypatch):
    monkeypatch.setattr(servicio, "pipeline", None)
    monkeypatch.setattr(servicio, "error", "archivo no encontrado")
    r = cliente.get("/health")
    assert r.status_code == 503
    assert r.json()["modelo_cargado"] is False
    assert cliente.post("/predict_one_row", json={}).status_code in (
        422,
        503,
    )


def test_docs_disponible(cliente):
    assert cliente.get("/docs").status_code == 200


# -------------------------------------------------------- /predict_one_row
def test_una_fila_igual_a_submission(cliente, ejemplos):
    for ejemplo in ejemplos:
        r = cliente.post("/predict_one_row", json=entrada(ejemplo))
        assert r.status_code == 200
        assert r.json()["item_cnt_month"] == pytest.approx(
            ejemplo["esperado"], abs=1e-4
        )


def test_una_fila_formato_respuesta(cliente, ejemplos):
    r = cliente.post("/predict_one_row", json=entrada(ejemplos[0]))
    cuerpo = r.json()
    assert set(cuerpo) == {"uuid", "item_cnt_month", "timestamp"}
    uuid.UUID(cuerpo["uuid"])
    assert FORMATO_TS.match(cuerpo["timestamp"])


def test_columnas_desordenadas_extra_y_sin_mes(cliente, ejemplos):
    ejemplo = entrada(ejemplos[1])
    esperado = cliente.post("/predict_one_row", json=ejemplo).json()
    variante = dict(reversed(list(ejemplo.items())))
    variante.pop("date_block_num")
    variante["columna_extra"] = "se ignora"
    r = cliente.post("/predict_one_row", json=variante)
    assert r.status_code == 200
    assert r.json()["item_cnt_month"] == esperado["item_cnt_month"]


def test_todo_null_se_imputa(cliente, ejemplos):
    nulos = {k: None for k in entrada(ejemplos[0])}
    r = cliente.post("/predict_one_row", json=nulos)
    assert r.status_code == 200
    assert 0 <= r.json()["item_cnt_month"] <= 20


@pytest.mark.parametrize("columna", ["shop_id", "par_lag_1", "precio_previo"])
def test_falta_columna_obligatoria_422(cliente, ejemplos, columna):
    datos = entrada(ejemplos[0])
    datos.pop(columna)
    r = cliente.post("/predict_one_row", json=datos)
    assert r.status_code == 422
    assert r.json()["detail"][0]["columna"] == columna


@pytest.mark.parametrize("valor", ["abc", "3", True])
def test_texto_en_columna_numerica_422(cliente, ejemplos, valor):
    datos = {**entrada(ejemplos[0]), "par_lag_1": valor}
    r = cliente.post("/predict_one_row", json=datos)
    assert r.status_code == 422
    assert "par_lag_1" in r.json()["detail"][0]["columna"]


def test_json_invalido_422(cliente):
    r = cliente.post(
        "/predict_one_row",
        content="{no es json",
        headers={"Content-Type": "application/json"},
    )
    assert r.status_code == 422
    assert r.json()["detail"][0]["columna"] == "cuerpo"


def test_prediccion_no_numerica_500(cliente, ejemplos, monkeypatch):
    monkeypatch.setattr(
        servicio, "predecir", lambda filas: np.array([math.nan])
    )
    r = cliente.post("/predict_one_row", json=entrada(ejemplos[0]))
    assert r.status_code == 500


def test_prediccion_fuera_de_rango_se_recorta(cliente, ejemplos, monkeypatch):
    monkeypatch.setattr(servicio, "predecir", lambda filas: np.array([21.5]))
    r = cliente.post("/predict_one_row", json=entrada(ejemplos[0]))
    assert r.json()["item_cnt_month"] == 20


# --------------------------------------------------- /predict_multiple_rows
def test_varias_filas_orden_y_valores(cliente, ejemplos):
    lote = [entrada(e) for e in ejemplos]
    r = cliente.post("/predict_multiple_rows", json=lote)
    assert r.status_code == 200
    resultados = r.json()
    assert [x["fila"] for x in resultados] == list(range(1, len(lote) + 1))
    for resultado, ejemplo in zip(resultados, ejemplos, strict=True):
        assert resultado["error"] is None
        assert resultado["item_cnt_month"] == pytest.approx(
            ejemplo["esperado"], abs=1e-4
        )
    assert len({x["timestamp"] for x in resultados}) == 1
    assert len({x["uuid"] for x in resultados}) == len(lote)


def test_fila_invalida_no_detiene_el_lote(cliente, ejemplos):
    lote = [
        entrada(ejemplos[0]),
        {"shop_id": "abc"},
        "no es un objeto",
        entrada(ejemplos[1]),
    ]
    resultados = cliente.post("/predict_multiple_rows", json=lote).json()
    assert resultados[0]["error"] is None
    assert resultados[1]["item_cnt_month"] is None
    assert "shop_id" in resultados[1]["error"]
    assert resultados[2]["item_cnt_month"] is None
    assert resultados[2]["error"]
    assert resultados[3]["item_cnt_month"] == pytest.approx(
        ejemplos[1]["esperado"], abs=1e-4
    )


@pytest.mark.parametrize("cuerpo", [[], {"shop_id": 1}, "texto", [{}] * 1001])
def test_lote_invalido_422(cliente, cuerpo):
    r = cliente.post("/predict_multiple_rows", json=cuerpo)
    assert r.status_code == 422


def test_lote_de_1000_pares(cliente, ejemplos):
    lote = [entrada(ejemplos[i % len(ejemplos)]) for i in range(1000)]
    r = cliente.post("/predict_multiple_rows", json=lote)
    assert r.status_code == 200
    assert len(r.json()) == 1000


def test_lote_valor_no_numerico_marca_la_fila(cliente, ejemplos, monkeypatch):
    monkeypatch.setattr(
        servicio, "predecir", lambda filas: np.array([1.0, math.inf])
    )
    lote = [entrada(ejemplos[0]), entrada(ejemplos[1])]
    resultados = cliente.post("/predict_multiple_rows", json=lote).json()
    assert resultados[0]["item_cnt_month"] == 1.0
    assert resultados[1]["item_cnt_month"] is None
    assert "no numérico" in resultados[1]["error"]


# ------------------------------------------------------------------- logs
def test_log_registra_uuid_y_advertencias(cliente, ejemplos, ruta_log):
    datos = {
        **entrada(ejemplos[0]),
        "shop_id": 99,
        "item_category_id": 999,
        "par_lag_3": None,
    }
    id_solicitud = cliente.post("/predict_one_row", json=datos).json()["uuid"]
    texto = ruta_log.read_text(encoding="utf-8")
    lineas = [x for x in texto.splitlines() if id_solicitud in x]
    assert any("shop_id=99 no se vio" in x for x in lineas)
    assert any("item_category_id=999 no se vio" in x for x in lineas)
    assert any("par_lag_3" in x and "imputados" in x for x in lineas)


def test_log_registra_prediccion_fuera_de_rango(
    cliente, ejemplos, monkeypatch, ruta_log
):
    monkeypatch.setattr(servicio, "predecir", lambda filas: np.array([-0.5]))
    id_solicitud = cliente.post(
        "/predict_one_row", json=entrada(ejemplos[0])
    ).json()["uuid"]
    texto = ruta_log.read_text(encoding="utf-8")
    assert f"{id_solicitud} | predicción fuera del rango esperado" in texto


def test_log_registra_uuid_de_solicitud_rechazada(cliente, ruta_log):
    r = cliente.post("/predict_one_row", json={"shop_id": "abc"})
    assert r.status_code == 422
    id_solicitud = r.json()["uuid"]
    uuid.UUID(id_solicitud)
    texto = ruta_log.read_text(encoding="utf-8")
    assert f"{id_solicitud} | /predict_one_row | 422 |" in texto
