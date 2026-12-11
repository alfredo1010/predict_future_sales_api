"""Transformadores propios del pipeline del proyecto 2 (copia para el API).

Copia de ``predict_future_sales/transformers.py`` del repositorio de
investigación, con la misma lógica y solo docstrings y tipos agregados.
``pipeline_completo.pkl`` guarda la ruta de estas clases, no su código: por
eso deben existir con este mismo nombre de módulo. Si se cambia la lógica,
hay que volver a generar el ``.pkl`` en el repositorio de investigación.
"""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class Mapper(BaseEstimator, TransformerMixin):
    """Crea columnas nuevas traduciendo una columna con un diccionario fijo.

    ``mapeos`` = {columna_nueva: (columna_origen, diccionario)}. Los valores
    sin traducción quedan nulos (los rellena el imputador categórico).
    No aprende nada de los datos.
    """

    def __init__(self, mapeos: dict) -> None:
        """Guarda los diccionarios de traducción.

        Args:
            mapeos: {columna_nueva: (columna_origen, diccionario)}.
        """
        self.mapeos = mapeos

    def fit(self, X: pd.DataFrame, y: Any = None) -> "Mapper":
        """Registra las columnas de entrada.

        Args:
            X: Tabla de entrada.
            y: No se usa.

        Returns:
            El propio transformador.
        """
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Agrega las columnas traducidas.

        Args:
            X: Tabla de entrada.

        Returns:
            Copia de ``X`` con las columnas nuevas al final.
        """
        check_is_fitted(self, "feature_names_in_")
        resultado = X.copy()
        for nueva, (origen, diccionario) in self.mapeos.items():
            resultado[nueva] = (
                resultado[origen].map(diccionario).astype(object)
            )
        return resultado

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Nombres de salida: los de entrada más las columnas nuevas.

        Args:
            input_features: No se usa.

        Returns:
            Arreglo con los nombres de las columnas de salida.
        """
        return np.asarray(
            [*self.feature_names_in_, *self.mapeos], dtype=object
        )


class IndicadorNulo(BaseEstimator, TransformerMixin):
    """Agrega una bandera 0/1 que vale 1 cuando ``columna`` es nula."""

    def __init__(self, columna: str, nombre: str) -> None:
        """Guarda la columna a revisar y el nombre de la bandera.

        Args:
            columna: Columna cuyos nulos se marcan.
            nombre: Nombre de la columna bandera.
        """
        self.columna = columna
        self.nombre = nombre

    def fit(self, X: pd.DataFrame, y: Any = None) -> "IndicadorNulo":
        """Registra las columnas de entrada.

        Args:
            X: Tabla de entrada.
            y: No se usa.

        Returns:
            El propio transformador.
        """
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Agrega la bandera (antes de imputar la columna).

        Args:
            X: Tabla de entrada.

        Returns:
            Copia de ``X`` con la bandera al final.
        """
        check_is_fitted(self, "feature_names_in_")
        return X.assign(**{self.nombre: X[self.columna].isna().astype("int8")})

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Nombres de salida: los de entrada más la bandera.

        Args:
            input_features: No se usa.

        Returns:
            Arreglo con los nombres de las columnas de salida.
        """
        return np.asarray([*self.feature_names_in_, self.nombre], dtype=object)


class ImputadorMedianaPorGrupo(BaseEstimator, TransformerMixin):
    """Rellena la primera columna con la mediana de su grupo (segunda).

    Si el grupo no se vio en el ajuste, usa la mediana global. Devuelve
    solo la columna imputada.
    """

    def fit(
        self, X: pd.DataFrame, y: Any = None
    ) -> "ImputadorMedianaPorGrupo":
        """Aprende la mediana por grupo y la mediana global.

        Args:
            X: Tabla con la columna a imputar y la columna de grupo.
            y: No se usa.

        Returns:
            El propio transformador.
        """
        valor, grupo = X.columns[:2]
        self.columna_ = valor
        self.medianas_ = X.groupby(grupo)[valor].median().dropna().to_dict()
        self.mediana_global_ = float(X[valor].median())
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Rellena los nulos con la mediana aprendida.

        Args:
            X: Tabla con la columna a imputar y la columna de grupo.

        Returns:
            Tabla con solo la columna imputada.
        """
        check_is_fitted(self, "medianas_")
        valor, grupo = X.columns[:2]
        respaldo = (
            X[grupo]
            .map(self.medianas_)
            .astype("float64")
            .fillna(self.mediana_global_)
        )
        return X[valor].astype("float64").fillna(respaldo).to_frame(valor)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Nombre de salida: la columna imputada.

        Args:
            input_features: No se usa.

        Returns:
            Arreglo con el nombre de la columna de salida.
        """
        return np.asarray([self.columna_], dtype=object)


class TopeCuantil(BaseEstimator, TransformerMixin):
    """Limita cada columna por arriba en el cuantil aprendido en ``fit``."""

    def __init__(self, cuantil: float = 0.999) -> None:
        """Guarda el cuantil del tope.

        Args:
            cuantil: Cuantil (entre 0 y 1) que se usa como tope.
        """
        self.cuantil = cuantil

    def fit(self, X: pd.DataFrame, y: Any = None) -> "TopeCuantil":
        """Aprende el tope de cada columna.

        Args:
            X: Tabla de entrada.
            y: No se usa.

        Returns:
            El propio transformador.
        """
        self.topes_ = X.quantile(self.cuantil).to_dict()
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Recorta los valores por encima del tope.

        Args:
            X: Tabla de entrada.

        Returns:
            Tabla con los valores recortados.
        """
        check_is_fitted(self, "topes_")
        return X.clip(upper=pd.Series(self.topes_), axis=1)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Nombres de salida: los mismos de entrada.

        Args:
            input_features: No se usa.

        Returns:
            Arreglo con los nombres de las columnas.
        """
        return self.feature_names_in_


class CodificadorFrecuencia(BaseEstimator, TransformerMixin):
    """Reemplaza cada categoría por su proporción de filas en el ajuste.

    Las categorías no vistas reciben 0.
    """

    def fit(self, X: pd.DataFrame, y: Any = None) -> "CodificadorFrecuencia":
        """Aprende la frecuencia de cada categoría.

        Args:
            X: Tabla con las columnas categóricas.
            y: No se usa.

        Returns:
            El propio transformador.
        """
        self.frecuencias_ = {
            c: X[c].value_counts(normalize=True).to_dict() for c in X.columns
        }
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Reemplaza cada categoría por su frecuencia.

        Args:
            X: Tabla con las columnas categóricas.

        Returns:
            Tabla con las frecuencias.
        """
        check_is_fitted(self, "frecuencias_")
        return pd.DataFrame(
            {
                c: X[c].map(self.frecuencias_[c]).astype("float64").fillna(0.0)
                for c in X.columns
            },
            index=X.index,
        )

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Nombres de salida: ``<columna>_frecuencia``.

        Args:
            input_features: No se usa.

        Returns:
            Arreglo con los nombres de las columnas de salida.
        """
        return np.asarray(
            [f"{c}_frecuencia" for c in self.feature_names_in_], dtype=object
        )


def a_float32(X: Any) -> np.ndarray:
    """Convierte la matriz de variables a ``float32`` para el modelo.

    Args:
        X: Matriz o tabla de variables.

    Returns:
        Arreglo de numpy en ``float32``.
    """
    return np.asarray(X, dtype=np.float32)
