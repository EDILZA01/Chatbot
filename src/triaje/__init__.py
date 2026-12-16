"""Paquete principal del asistente de orientación y triaje clínico preliminar."""

from triaje.ambiguedad import AmbiguedadClinica, resolver_ambiguedades
from triaje.asercion import (
    EstadoAsercion,
    MencionClinica,
    ResultadoAsercion,
    analizar_aserciones,
    detectar_aserciones,
)
from triaje.clausulas import Clausula, segmentar_clausulas
from triaje.config_loader import (
    BaseConocimientoTriaje,
    ErrorConfiguracionTriaje,
    cargar_base_conocimiento,
)
from triaje.extraccion import (
    EntidadClinica,
    MencionExtraida,
    ResultadoExtraccion,
    TrazaDecision,
    extraer_menciones,
)
from triaje.gestor_dialogo import (
    EstadoAcumulado,
    EstadoDialogo,
    GestorDialogo,
    RespuestaDialogo,
    TransicionDialogo,
)
from triaje.motor_riesgo import (
    BanderaRiesgo,
    NivelRiesgo,
    ResultadoRiesgo,
    TrazaRiesgo,
    evaluar_riesgo,
)
from triaje.nlg import GeneradorNLG, ResultadoNLG, generar_mensaje_final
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
    "AmbiguedadClinica",
    "BanderaRiesgo",
    "Clausula",
    "EntidadClinica",
    "EstadoAsercion",
    "ErrorConfiguracionTriaje",
    "EstadoAcumulado",
    "MencionClinica",
    "MencionExtraida",
    "EstadoDialogo",
    "GeneradorNLG",
    "GestorDialogo",
    "NivelRiesgo",
    "PreprocesadorClinico",
    "RegistroCorreccion",
    "ResultadoPreprocesamiento",
    "ResultadoAsercion",
    "ResultadoExtraccion",
    "ResultadoRiesgo",
    "ResultadoNLG",
    "RespuestaDialogo",
    "TokenPreprocesado",
    "TrazaDecision",
    "TrazaRiesgo",
    "TransicionDialogo",
    "extraer_menciones",
    "evaluar_riesgo",
    "generar_mensaje_final",
    "cargar_base_conocimiento",
    "analizar_aserciones",
    "detectar_aserciones",
    "equivalen_sin_tildes",
    "preprocesar",
    "segmentar_clausulas",
    "resolver_ambiguedades",
    "quitar_tildes",
]
