"""Paquete principal del asistente de orientación y triaje clínico preliminar."""

from triaje.config_loader import (
    BaseConocimientoTriaje,
    ErrorConfiguracionTriaje,
    cargar_base_conocimiento,
)
from triaje.preprocesamiento import (
    PreprocesadorClinico,
    RegistroCorreccion,
    ResultadoPreprocesamiento,
    TokenPreprocesado,
    equivalen_sin_tildes,
    preprocesar,
    quitar_tildes,
)

__version__ = "0.2.0"

__all__ = [
    "BaseConocimientoTriaje",
    "ErrorConfiguracionTriaje",
    "PreprocesadorClinico",
    "RegistroCorreccion",
    "ResultadoPreprocesamiento",
    "TokenPreprocesado",
    "cargar_base_conocimiento",
    "equivalen_sin_tildes",
    "preprocesar",
    "quitar_tildes",
]
