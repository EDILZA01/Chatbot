"""Modelos de entrada y salida de la API."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from triaje.motor_riesgo import NivelRiesgo


class ChatRequest(BaseModel):
    """Turno de chat con límite de tamaño aplicado antes del procesamiento."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    session_id: str | None = Field(default=None, min_length=1, max_length=64)
    mensaje: str = Field(min_length=1, max_length=1000)

    @field_validator("mensaje")
    @classmethod
    def _validar_mensaje_no_vacio(cls, mensaje: str) -> str:
        if not mensaje.strip():
            raise ValueError("El mensaje no puede estar vacío.")
        return mensaje


class ResetRequest(BaseModel):
    """Identificador opcional de la conversación que se quiere descartar."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    session_id: str | None = Field(default=None, min_length=1, max_length=64)


class TelefonoRespuesta(BaseModel):
    """Teléfono configurable presentado como enlace de llamada en la interfaz."""

    model_config = ConfigDict(frozen=True)

    nombre: str = Field(min_length=2, max_length=80)
    numero: str = Field(pattern=r"^\+?[0-9][0-9 -]{1,19}$")


class ChatResponse(BaseModel):
    """Respuesta segura y procesable por la interfaz web."""

    model_config = ConfigDict(frozen=True)

    session_id: str
    respuesta: str
    nivel: NivelRiesgo | None
    finalizado: bool = Field(
        description=(
            "True si una emergencia bloqueó la sesión. La orientación normal permite "
            "añadir información en la misma consulta."
        )
    )
    alerta: bool
    turnos: int = Field(ge=0)
    telefonos: list[TelefonoRespuesta] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Estado mínimo del servicio, sin información clínica."""

    status: str
    debug_enabled: bool
