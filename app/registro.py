"""Registro de solicitudes y advertencias en ``logs/api.log``."""

import logging

from app.config import RUTA_LOG

FORMATO = "%(asctime)s | %(levelname)s | %(message)s"


def configurar_registro() -> logging.Logger:
    """Crea (una sola vez) el logger del API que escribe en ``api.log``.

    Returns:
        El logger ``api`` listo para usarse.
    """
    logger = logging.getLogger("api")
    if not logger.handlers:
        RUTA_LOG.parent.mkdir(parents=True, exist_ok=True)
        archivo = logging.FileHandler(RUTA_LOG, encoding="utf-8")
        archivo.setFormatter(
            logging.Formatter(FORMATO, datefmt="%Y-%m-%d %H:%M:%S")
        )
        logger.addHandler(archivo)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger
