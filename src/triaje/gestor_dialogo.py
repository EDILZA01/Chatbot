"""Máquina de estados conversacional en memoria para el flujo de triaje."""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from triaje.asercion import EstadoAsercion
from triaje.config_loader import (
    DEFAULT_CONFIG_DIR,
    BaseConocimientoTriaje,
    cargar_base_conocimiento,
)
from triaje.extraccion import (
    EntidadClinica,
    MencionExtraida,
    ResultadoExtraccion,
    TrazaDecision,
    extraer_menciones,
)
from triaje.gemini_nlu import interpretar_con_gemini
from triaje.motor_riesgo import (
    BanderaRiesgo,
    NivelRiesgo,
    ResultadoRiesgo,
    TrazaRiesgo,
    evaluar_riesgo,
)
from triaje.nlg import GeneradorNLG
from triaje.preprocesamiento import quitar_tildes

_ACTIVAS = {EstadoAsercion.PRESENTE, EstadoAsercion.OTRA_PERSONA, EstadoAsercion.INCIERTO}
_RESPUESTAS_SI = {"si", "sí", "claro", "afirmativo", "afirmativa"}
_RESPUESTAS_NO = {
    "no",
    "ninguno",
    "ninguna",
    "no tengo",
    "no presenta",
    "no lo tiene",
}
_NO_SE = {"no se", "no sé", "no estoy seguro", "no estoy segura", "no recuerdo"}
_FRAGMENTO_DURACION_RE = re.compile(
    r"\b(?:desde\s+hace\s+)?(?:hace\s+)?(\d+)\s+(d[ií]as?|semanas?|meses?|a[nñ]os?|horas?)\b",
    re.I,
)


class EstadoDialogo(StrEnum):
    """Estados externos de la máquina conversacional."""

    INICIO = "INICIO"
    IDENTIFICAR_PACIENTE = "IDENTIFICAR_PACIENTE"
    RECOLECCION = "RECOLECCION"
    CONFIRMACION_BANDERA = "CONFIRMACION_BANDERA"
    EVALUACION = "EVALUACION"
    EMERGENCIA_FINALIZADA = "EMERGENCIA_FINALIZADA"
    ORIENTACION = "ORIENTACION"
    FIN = "FIN"


_TERMINALES = {EstadoDialogo.EMERGENCIA_FINALIZADA}


class TransicionDialogo(BaseModel):
    """Transición de estado sin texto original del usuario."""

    model_config = ConfigDict(frozen=True)

    desde: EstadoDialogo
    hacia: EstadoDialogo
    turno: int = Field(ge=0)
    motivo: str


class EstadoAcumulado(BaseModel):
    """Instantánea clínica estructurada, sin transcripción ni fragmentos originales."""

    model_config = ConfigDict(frozen=True)

    sujeto_paciente: str
    menciones: list[MencionExtraida]
    entidades: list[EntidadClinica]
    turnos: int = Field(ge=0)
    intentos_por_dato: dict[str, int]
    datos_resueltos: list[str]
    dato_pendiente: str | None
    estado: EstadoDialogo


class RespuestaDialogo(BaseModel):
    """Respuesta segura para el turno actual."""

    model_config = ConfigDict(frozen=True)

    sesion_id: str
    estado: EstadoDialogo
    respuesta: str
    riesgo: ResultadoRiesgo | None
    turnos: int = Field(ge=0)
    requiere_respuesta: bool
    transiciones: list[TransicionDialogo]


@dataclass(slots=True)
class _Sesion:
    sesion_id: str
    estado: EstadoDialogo
    creada_en: float
    actualizada_en: float
    turnos: int = 0
    sujeto_paciente: str = "usuario"
    menciones: dict[tuple[str, str], MencionExtraida] = field(default_factory=dict)
    entidades: dict[tuple[str, str, str], EntidadClinica] = field(default_factory=dict)
    intentos_por_dato: dict[str, int] = field(default_factory=dict)
    datos_resueltos: set[str] = field(default_factory=set)
    dato_pendiente: str | None = None
    riesgo: ResultadoRiesgo | None = None
    respuesta_final: str | None = None
    transiciones: list[TransicionDialogo] = field(default_factory=list)


_TRANSICIONES_PERMITIDAS: dict[EstadoDialogo, set[EstadoDialogo]] = {
    EstadoDialogo.INICIO: {EstadoDialogo.RECOLECCION},
    EstadoDialogo.IDENTIFICAR_PACIENTE: {EstadoDialogo.EVALUACION},
    EstadoDialogo.RECOLECCION: {EstadoDialogo.EVALUACION},
    EstadoDialogo.CONFIRMACION_BANDERA: {EstadoDialogo.EVALUACION},
    EstadoDialogo.EVALUACION: {
        EstadoDialogo.IDENTIFICAR_PACIENTE,
        EstadoDialogo.RECOLECCION,
        EstadoDialogo.CONFIRMACION_BANDERA,
        EstadoDialogo.EMERGENCIA_FINALIZADA,
        EstadoDialogo.ORIENTACION,
    },
    EstadoDialogo.ORIENTACION: {EstadoDialogo.FIN},
    EstadoDialogo.EMERGENCIA_FINALIZADA: set(),
    EstadoDialogo.FIN: {EstadoDialogo.RECOLECCION},
}


def _normalizar(texto: str) -> str:
    return quitar_tildes(texto.casefold()).strip()


def _clave_sujeto(sujeto: str) -> str:
    normalizado = _normalizar(sujeto)
    return normalizado or "usuario"


def _es_correccion_sujeto(texto: str) -> bool:
    normalizado = _normalizar(texto)
    return bool(
        re.search(
            r"\b(?:no\s*,?\s*)?(?:me refer[ií]a|quise decir|quer[ií]a decir|hablaba de)\b",
            normalizado,
        )
    )


def _asercion_para_sujeto(
    asercion: EstadoAsercion,
    sujeto: str,
) -> EstadoAsercion:
    if asercion in {EstadoAsercion.PRESENTE, EstadoAsercion.OTRA_PERSONA}:
        return (
            EstadoAsercion.PRESENTE
            if _clave_sujeto(sujeto) == "usuario"
            else EstadoAsercion.OTRA_PERSONA
        )
    return asercion


def _grupo_etario(cantidad: int, unidad: str) -> str:
    unidad_normalizada = _normalizar(unidad)
    anios = (
        float(cantidad)
        if unidad_normalizada.startswith(("ano", "año"))
        else cantidad / 12 if unidad_normalizada.startswith("mes") else cantidad / 52
    )
    if anios < 1:
        return "lactante"
    if anios < 12:
        return "nino"
    if anios < 18:
        return "adolescente"
    if anios >= 60:
        return "adulto_mayor"
    return "adulto"


def _normalizar_duracion(valor: str) -> str:
    normalizado = _normalizar(valor)
    normalizado = re.sub(r"\s+", " ", normalizado)
    if "desde que" in normalizado and "despert" in normalizado:
        return "desde_despertar"
    if "toda la noche" in normalizado or "toda noche" in normalizado:
        return "toda_la_noche"
    if "toda la manana" in normalizado or "toda manana" in normalizado:
        return "toda_la_manana"
    if "toda la tarde" in normalizado or "toda tarde" in normalizado:
        return "toda_la_tarde"
    if "ayer" in normalizado:
        return "desde_ayer" if normalizado.startswith("desde") else "ayer"
    match = _FRAGMENTO_DURACION_RE.search(normalizado)
    if match:
        unidad = _normalizar(match.group(2)).replace(" ", "_")
        prefijo = "desde_hace_" if normalizado.startswith("desde") else "hace_"
        return f"{prefijo}{match.group(1)}_{unidad}"
    if "semana" in normalizado:
        return "aproximadamente_una_semana"
    if "mes" in normalizado:
        return "aproximadamente_un_mes"
    return "duracion_reportada"


def _sanitizar_mencion(mencion: MencionExtraida, sujeto: str | None = None) -> MencionExtraida:
    sujeto_final = sujeto if sujeto is not None else mencion.sujeto
    return mencion.model_copy(
        update={
            "texto_original": "",
            "offset": 0,
            "start_char": 0,
            "end_char": 0,
            "sujeto": sujeto_final,
            "asercion": _asercion_para_sujeto(mencion.asercion, sujeto_final),
            "traza": [],
        }
    )


def _sanitizar_entidad(
    entidad: EntidadClinica,
    sujeto: str | None = None,
) -> EntidadClinica:
    sujeto_final = sujeto if sujeto is not None else entidad.sujeto
    valor = entidad.valor_normalizado
    if entidad.tipo == "duracion" and isinstance(valor, str):
        valor = _normalizar_duracion(valor)
    return entidad.model_copy(
        update={
            "texto_original": "",
            "offset": 0,
            "start_char": 0,
            "end_char": 0,
            "valor_normalizado": valor,
            "sujeto": sujeto_final,
            "traza": [],
        }
    )


def _sanitizar_riesgo(riesgo: ResultadoRiesgo) -> ResultadoRiesgo:
    return riesgo.model_copy(
        update={
            "banderas": [
                bandera.model_copy(update={"texto_original": ""}) for bandera in riesgo.banderas
            ],
            "traza": [item.model_copy(update={"evidencia": ""}) for item in riesgo.traza],
        }
    )


class GestorDialogo:
    """Conduce una conversación de triaje, manteniendo solo datos estructurados en RAM.

    Las sesiones son locales a esta instancia/proceso. En despliegues con varios
    workers se requiere afinidad de sesión o un almacén compartido con TTL; nunca
    se debe persistir la transcripción del usuario.
    """

    def __init__(
        self,
        *,
        base: BaseConocimientoTriaje | None = None,
        config_dir: str | Path = DEFAULT_CONFIG_DIR,
        ttl_segundos: float = 1800.0,
        reloj: Callable[[], float] = time.monotonic,
        usar_semantica: bool | None = None,
        generador_nlg: GeneradorNLG | None = None,
    ) -> None:
        if ttl_segundos <= 0:
            raise ValueError("ttl_segundos debe ser mayor que cero.")
        self._base = base or cargar_base_conocimiento(config_dir)
        self._config_dir = Path(config_dir)
        self._ttl_segundos = ttl_segundos
        self._reloj = reloj
        self._usar_semantica = usar_semantica
        self._nlg = generador_nlg or GeneradorNLG(base=self._base)
        self._sesiones: dict[str, _Sesion] = {}
        self._lock = threading.RLock()

    def iniciar_conversacion(self) -> RespuestaDialogo:
        """Crea una sesión y realiza la primera pregunta de síntomas."""
        with self._lock:
            ahora = self._reloj()
            self._expirar_sesiones(ahora)
            sesion = self._nueva_sesion(ahora)
            cambios: list[TransicionDialogo] = []
            self._transicionar(sesion, EstadoDialogo.RECOLECCION, "inicio de conversación", cambios)
            respuesta = self._mensaje_bienvenida()
            sesion.dato_pendiente = "sintomas"
            sesion.intentos_por_dato["sintomas"] = 1
            return self._respuesta(
                sesion,
                EstadoDialogo.RECOLECCION,
                respuesta,
                cambios,
                requiere_respuesta=True,
            )

    def reiniciar_conversacion(self, sesion_id: str | None = None) -> RespuestaDialogo:
        """Descarta una sesión previa y crea otra sin conservar su contexto clínico."""
        with self._lock:
            if sesion_id:
                self._sesiones.pop(sesion_id, None)
            return self.iniciar_conversacion()

    def procesar_turno(self, mensaje: str, sesion_id: str | None = None) -> RespuestaDialogo:
        """Interpreta el turno actual, reemplaza correcciones y reevalúa todo el caso."""
        with self._lock:
            ahora = self._reloj()
            self._expirar_sesiones(ahora)
            sesion = self._obtener_o_crear_sesion(sesion_id, ahora)
            if sesion.estado in _TERMINALES:
                return self._respuesta_terminal(sesion)

            cambios: list[TransicionDialogo] = []
            if sesion.estado == EstadoDialogo.FIN:
                self._transicionar(
                    sesion,
                    EstadoDialogo.RECOLECCION,
                    "el usuario añadió información tras la orientación",
                    cambios,
                )
            sesion.turnos += 1
            sesion.actualizada_en = ahora
            if sesion.estado == EstadoDialogo.INICIO:
                self._transicionar(
                    sesion, EstadoDialogo.RECOLECCION, "inicio de conversación", cambios
                )
            self._transicionar(sesion, EstadoDialogo.EVALUACION, "procesamiento del turno", cambios)

            mensaje_limpio = mensaje.strip() if isinstance(mensaje, str) else ""
            max_caracteres = self._base.config_doc.conversacion.longitud_maxima_mensaje_caracteres
            mensaje_valido = bool(mensaje_limpio) and len(mensaje_limpio) <= max_caracteres
            extraccion = (
                extraer_menciones(
                    mensaje_limpio,
                    base=self._base,
                    config_dir=self._config_dir,
                    usar_semantica=self._usar_semantica,
                )
                if mensaje_valido
                else None
            )
            menciones_nuevas = list(extraccion.menciones) if extraccion else []
            entidades_nuevas = list(extraccion.entidades) if extraccion else []
            ambiguedades_actuales = list(extraccion.ambiguedades) if extraccion else []
            normalizado_turno = _normalizar(mensaje_limpio)
            consulta_local = (
                self._detectar_consulta_vitalcor_local(normalizado_turno)
                if mensaje_valido and not menciones_nuevas and not ambiguedades_actuales
                else None
            )
            if consulta_local is not None:
                return self._responder_consulta_vitalcor(consulta_local, sesion, cambios)

            hay_bandera_local = any(
                mencion.tipo == "bandera_roja" for mencion in menciones_nuevas
            )
            debe_consultar_gemini = (
                mensaje_valido
                and not hay_bandera_local
                and (
                    (not menciones_nuevas and not ambiguedades_actuales)
                    or len(mensaje_limpio.split()) >= 6
                )
                and self._tipo_mensaje_no_clinico(mensaje_limpio) not in {"saludo", "vacio"}
                and self._intencion_sin_sintomas(mensaje_limpio) is None
                and normalizado_turno not in (_RESPUESTAS_SI | _RESPUESTAS_NO | _NO_SE)
            )
            if debe_consultar_gemini:
                gemini_res = interpretar_con_gemini(
                    mensaje_limpio,
                    self._base,
                    pregunta_pendiente=(
                        self._texto_pregunta(sesion.dato_pendiente)
                        if sesion.dato_pendiente
                        else None
                    ),
                )
                if gemini_res is not None:
                    if gemini_res.menciones:
                        existentes = {(m.concepto, m.sujeto) for m in menciones_nuevas}
                        for mencion_g in gemini_res.menciones:
                            if (mencion_g.concepto, mencion_g.sujeto) not in existentes:
                                menciones_nuevas.append(mencion_g)
                    hay_bandera_gemini = any(
                        mencion.tipo == "bandera_roja" for mencion in menciones_nuevas
                    )
                    if gemini_res.emergencia_no_catalogada and not hay_bandera_gemini:
                        riesgo_emergencia = ResultadoRiesgo(
                            nivel=NivelRiesgo.EMERGENCIA,
                            motivo=(
                                "Su caso es una emergencia aunque no sea del corazón. "
                                "En VitalCor lo atenderemos y estabilizaremos de inmediato "
                                "y, si hace falta, coordinaremos el traslado al hospital adecuado."
                            ),
                            banderas=[
                                BanderaRiesgo(
                                    concepto="EMERGENCIA_NO_CATALOGADA",
                                    nombre="emergencia o trauma grave reportado",
                                    texto_original="",
                                    asercion=EstadoAsercion.PRESENTE,
                                    confianza=0.90,
                                    sujeto=sesion.sujeto_paciente,
                                    estado="ACTIVA",
                                    requiere_confirmacion=False,
                                )
                            ],
                            puntaje=1.0,
                            traza=[
                                TrazaRiesgo(
                                    regla="R_EMERGENCIA_NO_CATALOGADA",
                                    decision="EMERGENCIA",
                                    evidencia="emergencia_no_catalogada=True",
                                    justificacion=(
                                        "El respaldo NLU detectó una emergencia grave; "
                                        "se activa estabilización inmediata (Ley N.° 27604)."
                                    ),
                                )
                            ],
                            requiere_confirmacion=False,
                        )
                        sesion.riesgo = riesgo_emergencia
                        return self._finalizar_emergencia(sesion, riesgo_emergencia, cambios)
                    if gemini_res.consulta_informativa is not None and not menciones_nuevas:
                        return self._responder_consulta_vitalcor(
                            gemini_res.consulta_informativa, sesion, cambios
                        )
                    if (
                        (gemini_res.fuera_de_dominio or gemini_res.es_menor_o_gestante is not None)
                        and not menciones_nuevas
                    ):
                        return self._responder_fuera_de_dominio(
                            gemini_res.area_excluida,
                            gemini_res.es_menor_o_gestante,
                            sesion,
                            cambios,
                        )
                    if gemini_res.respuesta_conversacional and not menciones_nuevas:
                        return self._respuesta(
                            sesion,
                            EstadoDialogo.RECOLECCION,
                            gemini_res.respuesta_conversacional,
                            cambios,
                            requiere_respuesta=True,
                        )
            correccion_sujeto = _es_correccion_sujeto(mensaje_limpio)
            sujeto_explicito = self._sujeto_explicito(extraccion)
            if correccion_sujeto and sujeto_explicito:
                self._reidentificar_paciente(sesion, sujeto_explicito)
            elif not sesion.menciones and sesion.sujeto_paciente == "usuario" and sujeto_explicito:
                sesion.sujeto_paciente = sujeto_explicito

            pendiente_antes = sesion.dato_pendiente
            respuestas_confirmacion: dict[str, object] = {}
            if pendiente_antes and pendiente_antes.startswith("confirmacion:"):
                concepto = self._concepto_pendiente(pendiente_antes)
                negacion_explicita = any(
                    mencion.concepto == concepto
                    and mencion.asercion == EstadoAsercion.NEGADO
                    and _clave_sujeto(mencion.sujeto) == _clave_sujeto(sesion.sujeto_paciente)
                    for mencion in menciones_nuevas
                )
                if negacion_explicita:
                    sesion.dato_pendiente = None
                elif not correccion_sujeto and _normalizar(mensaje_limpio) in _RESPUESTAS_NO:
                    self._actualizar_asercion(sesion, concepto, EstadoAsercion.NEGADO)
                    sesion.dato_pendiente = None
                elif not correccion_sujeto and _normalizar(mensaje_limpio) in _RESPUESTAS_SI:
                    self._actualizar_asercion(sesion, concepto, EstadoAsercion.PRESENTE)
                    sesion.dato_pendiente = None
                else:
                    respuestas_confirmacion[concepto] = mensaje_limpio

            if sesion.dato_pendiente and not sesion.dato_pendiente.startswith("confirmacion:"):
                respuesta_valida, menciones_sinteticas, entidades_sinteticas = (
                    self._interpretar_respuesta_dato(
                        sesion,
                        sesion.dato_pendiente,
                        mensaje_limpio,
                        menciones_nuevas,
                        entidades_nuevas,
                    )
                )
                if respuesta_valida:
                    menciones_nuevas.extend(menciones_sinteticas)
                    entidades_nuevas.extend(entidades_sinteticas)
                    sesion.datos_resueltos.add(sesion.dato_pendiente)
                    sesion.dato_pendiente = None
                elif self._dato_ya_no_aplica(sesion, sesion.dato_pendiente, menciones_nuevas):
                    sesion.datos_resueltos.add(sesion.dato_pendiente)
                    sesion.dato_pendiente = None

            if sesion.sujeto_paciente != "usuario" and pendiente_antes:
                hay_sujeto_nuevo = sujeto_explicito is not None
                if not hay_sujeto_nuevo:
                    menciones_nuevas = [
                        (
                            mencion.model_copy(
                                update={
                                    "sujeto": sesion.sujeto_paciente,
                                    "asercion": _asercion_para_sujeto(
                                        mencion.asercion, sesion.sujeto_paciente
                                    ),
                                }
                            )
                            if mencion.sujeto == "usuario"
                            else mencion
                        )
                        for mencion in menciones_nuevas
                    ]
                    entidades_nuevas = [
                        (
                            entidad.model_copy(update={"sujeto": sesion.sujeto_paciente})
                            if entidad.sujeto == "usuario" and entidad.tipo != "sujeto"
                            else entidad
                        )
                        for entidad in entidades_nuevas
                    ]

            self._integrar_menciones(sesion, menciones_nuevas)
            self._integrar_entidades(sesion, entidades_nuevas)
            if sesion.dato_pendiente in {
                "duracion",
                "intensidad",
                "comorbilidades",
            } and not self._sintomas_activos(sesion):
                sesion.datos_resueltos.add(sesion.dato_pendiente)
                sesion.dato_pendiente = None
            for entidad in entidades_nuevas:
                if entidad.tipo == "edad" and isinstance(entidad.valor_normalizado, int | float):
                    if entidad.sujeto == sesion.sujeto_paciente:
                        sesion.datos_resueltos.add("edad")
                elif entidad.tipo == "duracion":
                    sesion.datos_resueltos.add("duracion")
                elif entidad.tipo == "intensidad":
                    sesion.datos_resueltos.add("intensidad")
                elif entidad.tipo == "comorbilidad":
                    sesion.datos_resueltos.add("comorbilidades")

            confirmacion_previa = bool(
                sesion.riesgo is not None
                and pendiente_antes is not None
                and pendiente_antes.startswith("confirmacion:")
            )
            if not confirmacion_previa and not self._hay_evidencia_clinica(
                sesion,
                ambiguedades_actuales,
            ):
                return self._procesar_sin_sintomas(
                    sesion,
                    mensaje_limpio,
                    pendiente_antes,
                    cambios,
                )

            riesgo = self._evaluar_sesion(sesion, ambiguedades_actuales, respuestas_confirmacion)
            sesion.riesgo = _sanitizar_riesgo(riesgo)

            if riesgo.nivel == NivelRiesgo.EMERGENCIA:
                return self._finalizar_emergencia(sesion, riesgo, cambios)

            max_turnos = self._base.config_doc.conversacion.max_turnos
            if sesion.turnos >= max_turnos:
                if riesgo.requiere_confirmacion:
                    pendientes = [
                        bandera
                        for bandera in riesgo.banderas
                        if bandera.estado == "PENDIENTE_CONFIRMACION"
                    ]
                    denegaciones_inciertas = {
                        bandera.concepto: "sin respuesta confirmatoria" for bandera in pendientes
                    }
                    riesgo = self._evaluar_sesion(
                        sesion,
                        ambiguedades_actuales,
                        denegaciones_inciertas,
                    )
                    sesion.riesgo = _sanitizar_riesgo(riesgo)
                    if riesgo.nivel == NivelRiesgo.EMERGENCIA:
                        return self._finalizar_emergencia(sesion, riesgo, cambios)
                return self._finalizar_por_limite(sesion, riesgo, cambios)

            if riesgo.requiere_confirmacion:
                bandera = next(
                    (item for item in riesgo.banderas if item.estado == "PENDIENTE_CONFIRMACION"),
                    None,
                )
                if bandera:
                    return self._preguntar_confirmacion(sesion, bandera, cambios)

            if sesion.dato_pendiente and not sesion.dato_pendiente.startswith("confirmacion:"):
                intentos = sesion.intentos_por_dato.get(sesion.dato_pendiente, 0)
                max_intentos = min(
                    2,
                    self._base.config_doc.conversacion.max_intentos_aclaracion,
                )
                if intentos < max_intentos:
                    return self._repetir_pregunta_pendiente(
                        sesion,
                        sesion.dato_pendiente,
                        cambios,
                        mensaje_limpio,
                    )
                sesion.datos_resueltos.add(sesion.dato_pendiente)
                sesion.dato_pendiente = None

            if not mensaje_valido or not self._tiene_contenido_clinico(
                menciones_nuevas,
                entidades_nuevas,
                ambiguedades_actuales,
            ):
                tipo = self._tipo_mensaje_no_clinico(mensaje_limpio)
                prefijo = self._respuesta_redireccion(tipo)
            else:
                prefijo = ""

            pregunta = self._siguiente_pregunta(sesion)
            if pregunta:
                respuesta, estado_pregunta, dato = pregunta
                if (
                    sesion.turnos == 1
                    and pendiente_antes is None
                    and dato == "sintomas"
                    and not self._tiene_contenido_clinico(
                        menciones_nuevas,
                        entidades_nuevas,
                        ambiguedades_actuales,
                    )
                ):
                    respuesta = self._mensaje_bienvenida()
                    if tipo := self._tipo_mensaje_no_clinico(mensaje_limpio):
                        if tipo not in {"saludo", "vacio"}:
                            respuesta = f"{self._respuesta_redireccion(tipo)}\n\n{respuesta}"
                elif prefijo:
                    respuesta = f"{prefijo} {respuesta}"
                self._emitir_pregunta(sesion, dato, estado_pregunta, cambios)
                return self._respuesta(
                    sesion,
                    estado_pregunta,
                    respuesta,
                    cambios,
                    requiere_respuesta=True,
                )

            respuesta_final = self._mensaje_orientacion(riesgo, sesion)
            self._transicionar(
                sesion, EstadoDialogo.ORIENTACION, "datos suficientes o no disponibles", cambios
            )
            self._transicionar(sesion, EstadoDialogo.FIN, "orientación entregada", cambios)
            sesion.respuesta_final = respuesta_final
            return self._respuesta(
                sesion,
                EstadoDialogo.ORIENTACION,
                respuesta_final,
                cambios,
                requiere_respuesta=True,
            )

    def obtener_estado(self, sesion_id: str) -> EstadoAcumulado | None:
        """Devuelve solo el estado clínico estructurado, sin fragmentos originales."""
        with self._lock:
            ahora = self._reloj()
            self._expirar_sesiones(ahora)
            sesion = self._sesiones.get(sesion_id)
            if sesion is None:
                return None
            return EstadoAcumulado(
                sujeto_paciente=sesion.sujeto_paciente,
                menciones=list(sesion.menciones.values()),
                entidades=list(sesion.entidades.values()),
                turnos=sesion.turnos,
                intentos_por_dato=dict(sesion.intentos_por_dato),
                datos_resueltos=sorted(sesion.datos_resueltos),
                dato_pendiente=sesion.dato_pendiente,
                estado=sesion.estado,
            )

    def _nueva_sesion(self, ahora: float) -> _Sesion:
        sesion = _Sesion(
            sesion_id=str(uuid4()),
            estado=EstadoDialogo.INICIO,
            creada_en=ahora,
            actualizada_en=ahora,
        )
        self._sesiones[sesion.sesion_id] = sesion
        return sesion

    def _obtener_o_crear_sesion(self, sesion_id: str | None, ahora: float) -> _Sesion:
        if sesion_id:
            existente = self._sesiones.get(sesion_id)
            if existente is not None:
                return existente
        return self._nueva_sesion(ahora)

    def _expirar_sesiones(self, ahora: float) -> None:
        expiradas = [
            sesion_id
            for sesion_id, sesion in self._sesiones.items()
            if ahora - sesion.actualizada_en >= self._ttl_segundos
        ]
        for sesion_id in expiradas:
            del self._sesiones[sesion_id]

    def _transicionar(
        self,
        sesion: _Sesion,
        destino: EstadoDialogo,
        motivo: str,
        cambios: list[TransicionDialogo],
    ) -> None:
        if destino == sesion.estado:
            return
        if destino not in _TRANSICIONES_PERMITIDAS[sesion.estado]:
            raise RuntimeError(f"Transición no permitida: {sesion.estado} -> {destino}.")
        cambio = TransicionDialogo(
            desde=sesion.estado,
            hacia=destino,
            turno=sesion.turnos,
            motivo=motivo,
        )
        sesion.estado = destino
        sesion.transiciones.append(cambio)
        cambios.append(cambio)

    def _sujeto_explicito(self, extraccion: ResultadoExtraccion | None) -> str | None:
        if extraccion is None:
            return None
        for entidad in extraccion.entidades:
            if entidad.tipo == "sujeto" and isinstance(entidad.valor_normalizado, str):
                return _clave_sujeto(entidad.valor_normalizado)
        for mencion in extraccion.menciones:
            if mencion.sujeto != "usuario":
                return _clave_sujeto(mencion.sujeto)
        return None

    def _reidentificar_paciente(self, sesion: _Sesion, sujeto: str) -> None:
        objetivo = _clave_sujeto(sujeto)
        if objetivo == sesion.sujeto_paciente:
            return
        sesion.sujeto_paciente = objetivo
        sesion.menciones = {
            (mencion.concepto, objetivo): _sanitizar_mencion(mencion, objetivo)
            for mencion in sesion.menciones.values()
        }
        sesion.entidades = {
            self._clave_entidad(entidad, objetivo): _sanitizar_entidad(entidad, objetivo)
            for entidad in sesion.entidades.values()
            if entidad.tipo != "edad"
        }
        sesion.datos_resueltos.discard("edad")

    def _actualizar_asercion(
        self,
        sesion: _Sesion,
        concepto: str,
        asercion: EstadoAsercion,
    ) -> None:
        claves = [
            clave
            for clave in sesion.menciones
            if clave[0] == concepto and clave[1] == _clave_sujeto(sesion.sujeto_paciente)
        ]
        if not claves:
            config = next((flag for flag in self._base.banderas_rojas if flag.id == concepto), None)
            if config:
                mencion = MencionExtraida(
                    concepto=concepto,
                    nombre_concepto=config.nombre,
                    texto_original="",
                    offset=0,
                    start_char=0,
                    end_char=0,
                    asercion=asercion,
                    clausula_id=0,
                    sujeto=sesion.sujeto_paciente,
                    confianza=config.confianza_minima,
                    tipo="bandera_roja",
                    capa="inferencia",
                    nivel_alerta="PROBABLE",
                    requiere_confirmacion=False,
                    traza=[],
                )
                sesion.menciones[(concepto, _clave_sujeto(sesion.sujeto_paciente))] = mencion
            return
        for clave in claves:
            mencion = sesion.menciones[clave]
            actualizada = mencion.model_copy(
                update={
                    "asercion": asercion,
                    "nivel_alerta": "PROBABLE" if asercion == EstadoAsercion.PRESENTE else None,
                    "requiere_confirmacion": False,
                }
            )
            sesion.menciones[clave] = actualizada

    def _integrar_menciones(
        self,
        sesion: _Sesion,
        menciones: list[MencionExtraida],
    ) -> None:
        for mencion in sorted(menciones, key=lambda item: (item.start_char, item.end_char)):
            guardada = _sanitizar_mencion(mencion)
            clave = (guardada.concepto, _clave_sujeto(guardada.sujeto))
            sesion.menciones[clave] = guardada

    def _clave_entidad(
        self,
        entidad: EntidadClinica,
        sujeto: str | None = None,
    ) -> tuple[str, str, str]:
        persona = _clave_sujeto(sujeto if sujeto is not None else entidad.sujeto)
        detalle = (
            str(entidad.valor_normalizado)
            if entidad.tipo in {"comorbilidad", "descriptor_dolor"}
            else ""
        )
        return entidad.tipo, persona, _normalizar(detalle)

    def _integrar_entidades(
        self,
        sesion: _Sesion,
        entidades: list[EntidadClinica],
    ) -> None:
        for entidad in entidades:
            guardada = _sanitizar_entidad(entidad)
            sesion.entidades[self._clave_entidad(guardada)] = guardada

    def _interpretar_respuesta_dato(
        self,
        sesion: _Sesion,
        dato: str,
        mensaje: str,
        menciones: list[MencionExtraida],
        entidades: list[EntidadClinica],
    ) -> tuple[bool, list[MencionExtraida], list[EntidadClinica]]:
        sintesis_menciones: list[MencionExtraida] = []
        sintesis_entidades: list[EntidadClinica] = []
        normalizado = _normalizar(mensaje)
        sujeto = sesion.sujeto_paciente

        if dato == "sintomas":
            tiene_sintoma = any(
                mencion.tipo in {"sintoma", "bandera_roja", "inferencia"}
                and mencion.asercion in _ACTIVAS
                for mencion in menciones
            )
            reporto_negacion = any(
                mencion.tipo in {"sintoma", "bandera_roja", "inferencia"}
                and mencion.asercion == EstadoAsercion.NEGADO
                for mencion in menciones
            )
            if (
                tiene_sintoma
                or reporto_negacion
                or normalizado
                in {
                    *_RESPUESTAS_NO,
                    "nada",
                    "no tengo sintomas",
                }
            ):
                return True, sintesis_menciones, sintesis_entidades
            return False, sintesis_menciones, sintesis_entidades

        if dato == "edad":
            edad = next(
                (
                    entidad
                    for entidad in entidades
                    if entidad.tipo == "edad" and isinstance(entidad.valor_normalizado, int | float)
                ),
                None,
            )
            if edad is None:
                match = re.fullmatch(
                    r"\s*(\d{1,3})\s*(a[nñ]os?|meses?|semanas?)?\s*[.!]?\s*",
                    mensaje,
                    re.I,
                )
                if match:
                    cantidad = int(match.group(1))
                    unidad = match.group(2) or "años"
                    edad = self._crear_entidad(
                        "edad",
                        cantidad,
                        unidad,
                        sujeto,
                        grupo_etario=_grupo_etario(cantidad, unidad),
                    )
                    sintesis_entidades.append(edad)
            if edad is not None:
                return True, sintesis_menciones, sintesis_entidades
            return False, sintesis_menciones, sintesis_entidades

        if dato == "duracion":
            if any(entidad.tipo == "duracion" for entidad in entidades):
                return True, sintesis_menciones, sintesis_entidades
            return False, sintesis_menciones, sintesis_entidades

        if dato == "intensidad":
            if any(entidad.tipo == "intensidad" for entidad in entidades):
                return True, sintesis_menciones, sintesis_entidades
            nivel = (
                "1-3"
                if normalizado in {"un poco", "poquito", "leve", "apenas"}
                else (
                    "4-7"
                    if normalizado in {"moderado", "moderada", "regular", "medio", "media"}
                    else (
                        "8-10"
                        if normalizado in {"fuerte", "mucho", "mucha", "intenso", "intensa"}
                        else None
                    )
                )
            )
            if nivel:
                sintesis_entidades.append(
                    self._crear_entidad(
                        "intensidad",
                        nivel,
                        "/10_estimado",
                        sujeto,
                    )
                )
                return True, sintesis_menciones, sintesis_entidades
            return False, sintesis_menciones, sintesis_entidades

        if dato == "comorbilidades":
            if any(entidad.tipo == "comorbilidad" for entidad in entidades):
                return True, sintesis_menciones, sintesis_entidades
            if normalizado in _RESPUESTAS_NO:
                return True, sintesis_menciones, sintesis_entidades
            if normalizado in _RESPUESTAS_SI:
                sintesis_entidades.append(
                    self._crear_entidad(
                        "comorbilidad",
                        "comorbilidad_no_especificada",
                        None,
                        sujeto,
                        asercion=EstadoAsercion.PRESENTE,
                    )
                )
                return True, sintesis_menciones, sintesis_entidades
            return False, sintesis_menciones, sintesis_entidades

        return False, sintesis_menciones, sintesis_entidades

    def _crear_entidad(
        self,
        tipo: Literal[
            "duracion",
            "intensidad",
            "temperatura",
            "descriptor_dolor",
            "comorbilidad",
            "embarazo",
            "edad",
            "sujeto",
        ],
        valor: str | int | float,
        unidad: str | None,
        sujeto: str,
        *,
        grupo_etario: str | None = None,
        asercion: EstadoAsercion | None = None,
    ) -> EntidadClinica:
        return EntidadClinica(
            tipo=tipo,
            texto_original="",
            offset=0,
            start_char=0,
            end_char=0,
            valor_normalizado=valor,
            unidad=unidad,
            grupo_etario=grupo_etario,
            asercion=asercion,
            clausula_id=0,
            sujeto=sujeto,
            confianza=0.90,
            traza=[
                TrazaDecision(
                    capa="dialogo",
                    resultado=tipo,
                    confianza=0.90,
                    justificacion="Respuesta corta asociada a la pregunta pendiente.",
                )
            ],
        )

    def _dato_ya_no_aplica(
        self,
        sesion: _Sesion,
        dato: str,
        menciones_actuales: list[MencionExtraida],
    ) -> bool:
        if dato not in {"duracion", "intensidad", "comorbilidades"}:
            return False
        tiene_actual = any(
            mencion.tipo in {"sintoma", "bandera_roja", "inferencia"}
            and mencion.asercion in _ACTIVAS
            and _clave_sujeto(mencion.sujeto) == _clave_sujeto(sesion.sujeto_paciente)
            for mencion in menciones_actuales
        )
        return not tiene_actual and not self._sintomas_activos(sesion)

    def _sintomas_activos(self, sesion: _Sesion) -> list[MencionExtraida]:
        return [
            mencion
            for mencion in sesion.menciones.values()
            if mencion.tipo in {"sintoma", "bandera_roja", "inferencia"}
            and mencion.asercion in _ACTIVAS
            and _clave_sujeto(mencion.sujeto) == _clave_sujeto(sesion.sujeto_paciente)
        ]

    def _tiene_contenido_clinico(
        self,
        menciones: list[MencionExtraida],
        entidades: list[EntidadClinica],
        ambiguedades: list[object],
    ) -> bool:
        return bool(menciones or entidades or ambiguedades)

    def _hay_evidencia_clinica(
        self,
        sesion: _Sesion,
        ambiguedades: list[object],
    ) -> bool:
        sujeto = _clave_sujeto(sesion.sujeto_paciente)
        tiene_entidad_clinica = any(
            entidad.tipo in {"temperatura", "descriptor_dolor"}
            and _clave_sujeto(entidad.sujeto) == sujeto
            for entidad in sesion.entidades.values()
        )
        tiene_ambiguedad_clinica = any(
            getattr(ambiguedad, "tipo", None) != "mencion_incompleta"
            for ambiguedad in ambiguedades
        )
        return bool(
            self._sintomas_activos(sesion)
            or tiene_entidad_clinica
            or tiene_ambiguedad_clinica
        )

    def _intencion_sin_sintomas(
        self,
        mensaje: str,
    ) -> Literal["rechazo", "ausencia"] | None:
        normalizado = re.sub(r"\s+", " ", _normalizar(mensaje))
        if normalizado == "nada" or any(
            frase in normalizado
            for frase in (
                "no quiero",
                "no te voy a decir",
                "no te voy a contar",
                "no voy a contar",
                "prefiero no decir",
                "prefiero no contar",
                "dejalo asi",
                "dejalo",
            )
        ):
            return "rechazo"
        if normalizado in {
            "no",
            "ninguno",
            "ninguna",
            "estoy bien",
            "me siento bien",
            "todo bien",
            "no tengo sintomas",
            "no tengo molestias",
            "no siento molestias",
            "no me duele nada",
            "no siento nada",
            "ningun sintoma",
            "ninguna molestia",
        } or re.search(
            r"\bno\s+(?:tengo|siento)\s+(?:ningun|ninguna|nada|molestias|sintomas)\b",
            normalizado,
        ):
            return "ausencia"
        return None

    def _procesar_sin_sintomas(
        self,
        sesion: _Sesion,
        mensaje: str,
        pendiente_antes: str | None,
        cambios: list[TransicionDialogo],
    ) -> RespuestaDialogo:
        self._transicionar(
            sesion,
            EstadoDialogo.RECOLECCION,
            "sin evidencia clínica activa; se omite la evaluación de riesgo",
            cambios,
        )
        sesion.riesgo = None
        sesion.respuesta_final = None

        intencion = self._intencion_sin_sintomas(mensaje)
        if intencion is not None:
            sesion.dato_pendiente = None
            if intencion == "ausencia":
                sesion.datos_resueltos.add("sintomas")
            else:
                sesion.datos_resueltos.discard("sintomas")
            respuesta = self._nlg.mensaje_sin_sintomas(intencion)
            return self._respuesta(
                sesion,
                EstadoDialogo.RECOLECCION,
                respuesta,
                cambios,
                requiere_respuesta=True,
            )

        max_turnos = self._base.config_doc.conversacion.max_turnos
        if sesion.turnos >= max_turnos:
            sesion.dato_pendiente = None
            respuesta = self._nlg.mensaje_sin_sintomas("espera")
            return self._respuesta(
                sesion,
                EstadoDialogo.RECOLECCION,
                respuesta,
                cambios,
                requiere_respuesta=True,
            )

        if sesion.dato_pendiente and not sesion.dato_pendiente.startswith("confirmacion:"):
            intentos = sesion.intentos_por_dato.get(sesion.dato_pendiente, 0)
            max_intentos = min(
                2,
                self._base.config_doc.conversacion.max_intentos_aclaracion,
            )
            if intentos < max_intentos:
                return self._repetir_pregunta_pendiente(
                    sesion,
                    sesion.dato_pendiente,
                    cambios,
                    mensaje,
                )
            if sesion.dato_pendiente != "sintomas":
                sesion.datos_resueltos.add(sesion.dato_pendiente)
            sesion.dato_pendiente = None

        pregunta = self._siguiente_pregunta(sesion)
        if pregunta is None:
            respuesta = (
                "No logré identificar un síntoma específico en tu mensaje. "
                "Por favor descríbelo con otras palabras (por ejemplo: fiebre, "
                "dolor en el pecho, falta de aire, sangrado o mareo). Si es una "
                "urgencia grave, llama de inmediato al "
                f"{self._base.config_doc.telefonos_emergencia.samu.numero} (SAMU)."
            )
            return self._respuesta(
                sesion,
                EstadoDialogo.RECOLECCION,
                respuesta,
                cambios,
                requiere_respuesta=True,
            )

        texto_pregunta, estado_pregunta, dato = pregunta
        if (
            sesion.turnos == 1
            and pendiente_antes is None
            and dato == "sintomas"
        ):
            respuesta = self._mensaje_bienvenida()
            tipo = self._tipo_mensaje_no_clinico(mensaje)
            if tipo not in {"saludo", "vacio"}:
                respuesta = f"{self._respuesta_redireccion(tipo)}\n\n{respuesta}"
        else:
            respuesta = self._prefijo_redireccion(mensaje) + texto_pregunta
        self._emitir_pregunta(sesion, dato, estado_pregunta, cambios)
        return self._respuesta(
            sesion,
            estado_pregunta,
            respuesta,
            cambios,
            requiere_respuesta=True,
        )

    def _evaluar_sesion(
        self,
        sesion: _Sesion,
        ambiguedades: list[object],
        respuestas: Mapping[str, object] | None = None,
    ) -> ResultadoRiesgo:
        menciones = [
            mencion
            for mencion in sesion.menciones.values()
            if _clave_sujeto(mencion.sujeto) == _clave_sujeto(sesion.sujeto_paciente)
        ]
        entidades = [
            entidad
            for entidad in sesion.entidades.values()
            if _clave_sujeto(entidad.sujeto) == _clave_sujeto(sesion.sujeto_paciente)
        ]
        return evaluar_riesgo(
            menciones,
            entidades,
            ambiguedades,
            base=self._base,
            config_dir=self._config_dir,
            respuestas_confirmacion=respuestas,
            riesgo_previo=sesion.riesgo,
        )

    def _siguiente_pregunta(
        self,
        sesion: _Sesion,
    ) -> tuple[str, EstadoDialogo, str] | None:
        if not self._sintomas_activos(sesion):
            if "sintomas" not in sesion.datos_resueltos:
                return (
                    "¿Qué molestia o síntoma tienes actualmente? "
                    "Puedes describirlo o responder «ninguno».",
                    EstadoDialogo.RECOLECCION,
                    "sintomas",
                )
            return None

        if sesion.sujeto_paciente != "usuario" and not self._tiene_edad_exacta(sesion):
            if "edad" not in sesion.datos_resueltos:
                return (
                    f"¿Qué edad tiene {sesion.sujeto_paciente}? "
                    "Responde, por ejemplo, «8 meses» o «7 años».",
                    EstadoDialogo.IDENTIFICAR_PACIENTE,
                    "edad",
                )
        if not self._tiene_entidad(sesion, "duracion") and "duracion" not in sesion.datos_resueltos:
            return (
                "¿Desde cuándo tienes este síntoma? "
                "Responde, por ejemplo, «desde ayer» o «hace 3 días».",
                EstadoDialogo.RECOLECCION,
                "duracion",
            )
        if (
            not self._tiene_entidad(sesion, "intensidad")
            and "intensidad" not in sesion.datos_resueltos
        ):
            return (
                "¿Qué tan intenso es? Responde «leve», «moderado» o «fuerte».",
                EstadoDialogo.RECOLECCION,
                "intensidad",
            )
        if (
            not self._tiene_entidad(sesion, "comorbilidad")
            and "comorbilidades" not in sesion.datos_resueltos
        ):
            return (
                "¿Tienes alguna enfermedad crónica? Responde «no» o indica cuál, "
                "por ejemplo, diabetes, asma o cardiopatía.",
                EstadoDialogo.RECOLECCION,
                "comorbilidades",
            )
        return None

    def _tiene_edad_exacta(self, sesion: _Sesion) -> bool:
        return any(
            entidad.tipo == "edad"
            and isinstance(entidad.valor_normalizado, int | float)
            and _clave_sujeto(entidad.sujeto) == _clave_sujeto(sesion.sujeto_paciente)
            for entidad in sesion.entidades.values()
        )

    def _tiene_entidad(self, sesion: _Sesion, tipo: str) -> bool:
        return any(
            entidad.tipo == tipo
            and _clave_sujeto(entidad.sujeto) == _clave_sujeto(sesion.sujeto_paciente)
            for entidad in sesion.entidades.values()
        )

    def _emitir_pregunta(
        self,
        sesion: _Sesion,
        dato: str,
        estado: EstadoDialogo,
        cambios: list[TransicionDialogo],
    ) -> None:
        self._transicionar(sesion, estado, f"pregunta pendiente: {dato}", cambios)
        sesion.dato_pendiente = dato
        sesion.intentos_por_dato[dato] = sesion.intentos_por_dato.get(dato, 0) + 1

    def _preguntar_confirmacion(
        self,
        sesion: _Sesion,
        bandera: BanderaRiesgo,
        cambios: list[TransicionDialogo],
    ) -> RespuestaDialogo:
        sujeto = _clave_sujeto(bandera.sujeto)
        clave = f"confirmacion:{bandera.concepto}:{sujeto}"
        descripcion = bandera.nombre.casefold()
        if sujeto != "usuario":
            pregunta = (
                f"Para orientar a esa persona, ¿presenta ahora {descripcion}? Responde «sí» o «no»."
            )
        else:
            plantilla = (
                self._base.mensajes_doc.situaciones_conversacionales.confirmacion_bandera_roja
            )
            pregunta = plantilla.format(descripcion_bandera=descripcion)
        self._emitir_pregunta(sesion, clave, EstadoDialogo.CONFIRMACION_BANDERA, cambios)
        return self._respuesta(
            sesion,
            EstadoDialogo.CONFIRMACION_BANDERA,
            pregunta,
            cambios,
            requiere_respuesta=True,
        )

    def _concepto_pendiente(self, dato: str) -> str:
        partes = dato.split(":", 2)
        return partes[1] if len(partes) > 1 else ""

    def _repetir_pregunta_pendiente(
        self,
        sesion: _Sesion,
        dato: str,
        cambios: list[TransicionDialogo],
        mensaje: str,
    ) -> RespuestaDialogo:
        if dato.startswith("confirmacion:"):
            bandera = next(
                (
                    item
                    for item in (sesion.riesgo.banderas if sesion.riesgo else [])
                    if item.concepto == self._concepto_pendiente(dato)
                ),
                None,
            )
            if bandera:
                return self._preguntar_confirmacion(sesion, bandera, cambios)
        pregunta = self._texto_pregunta(dato, sesion.sujeto_paciente)
        respuesta = self._prefijo_redireccion(mensaje) + pregunta
        estado = EstadoDialogo.IDENTIFICAR_PACIENTE if dato == "edad" else EstadoDialogo.RECOLECCION
        self._emitir_pregunta(sesion, dato, estado, cambios)
        return self._respuesta(
            sesion,
            estado,
            respuesta,
            cambios,
            requiere_respuesta=True,
        )

    def _texto_pregunta(self, dato: str, sujeto: str = "usuario") -> str:
        if dato == "sintomas":
            return (
                "¿Qué molestia o síntoma tienes actualmente? "
                "Puedes describirlo o responder «ninguno»."
            )
        if dato == "edad":
            sujeto_pregunta = "esa persona" if sujeto == "usuario" else sujeto
            return (
                f"¿Qué edad tiene {sujeto_pregunta}? Responde, por ejemplo, «8 meses» o «7 años»."
            )
        if dato == "duracion":
            return (
                "¿Desde cuándo tienes este síntoma? "
                "Responde, por ejemplo, «desde ayer» o «hace 3 días»."
            )
        if dato == "intensidad":
            return "¿Qué tan intenso es? Responde «leve», «moderado» o «fuerte»."
        return (
            "¿Tienes alguna enfermedad crónica? Responde «no» o indica cuál, "
            "por ejemplo, diabetes, asma o cardiopatía."
        )

    def _finalizar_emergencia(
        self,
        sesion: _Sesion,
        riesgo: ResultadoRiesgo,
        cambios: list[TransicionDialogo],
    ) -> RespuestaDialogo:
        self._transicionar(
            sesion,
            EstadoDialogo.EMERGENCIA_FINALIZADA,
            "señal de emergencia identificada",
            cambios,
        )
        sesion.dato_pendiente = None
        sesion.respuesta_final = self._mensaje_emergencia(riesgo, sesion)
        return self._respuesta(
            sesion,
            EstadoDialogo.EMERGENCIA_FINALIZADA,
            sesion.respuesta_final,
            cambios,
            requiere_respuesta=False,
        )

    def _finalizar_por_limite(
        self,
        sesion: _Sesion,
        riesgo: ResultadoRiesgo,
        cambios: list[TransicionDialogo],
    ) -> RespuestaDialogo:
        self._transicionar(sesion, EstadoDialogo.ORIENTACION, "límite de turnos alcanzado", cambios)
        plantilla = self._base.mensajes_doc.situaciones_conversacionales.limite_turnos_alcanzado
        respuesta = plantilla.format(
            tel_minsa=self._base.config_doc.telefonos_emergencia.minsa_salud.numero,
            tel_samu=self._base.config_doc.telefonos_emergencia.samu.numero,
            recordatorio_alerta=self._base.mensajes_doc.avisos_legales.recordatorio_alerta,
        )
        orientacion = self._nlg.generar(riesgo, self._sintomas_activos(sesion)).mensaje
        respuesta = f"{respuesta}\n\n{orientacion}"
        self._transicionar(sesion, EstadoDialogo.FIN, "orientación final por límite", cambios)
        sesion.respuesta_final = respuesta
        sesion.dato_pendiente = None
        sesion.datos_resueltos.add("limite_turnos")
        return self._respuesta(
            sesion,
            EstadoDialogo.ORIENTACION,
            respuesta,
            cambios,
            requiere_respuesta=True,
        )

    def _detectar_consulta_vitalcor_local(self, normalizado: str) -> str | None:
        if self._base.clinica_doc is None:
            return None
        if re.search(
            r"\b(?:precio|precios|tarifa|tarifas|cuanto cuesta|costo|seguro|seguros|"
            r"essalud|sis|eps|cobertura|coberturas)\b",
            normalizado,
        ):
            return "tarifas_seguros"
        if re.search(
            r"\b(?:que pastilla|que medicamento|dosis|receta|interpreta mi ecg|"
            r"interpretar ecg|diagnosticame)\b",
            normalizado,
        ):
            return "medicamentos_diagnostico"
        if re.search(
            r"\b(?:horario|horarios|donde queda|direccion|ubicacion|telefono|"
            r"telefonos|whatsapp|sacar cita|requisitos para cita)\b",
            normalizado,
        ):
            return "horarios_ubicacion"
        if re.search(
            r"\b(?:que servicios|especialidades tienen|hacen ecocardiograma|"
            r"hacen electrocardiograma|hacen holter|hacen mapa|que examenes)\b",
            normalizado,
        ):
            return "servicios_examenes"
        return None

    def _responder_consulta_vitalcor(
        self,
        tipo: str,
        sesion: _Sesion,
        cambios: list[TransicionDialogo],
    ) -> RespuestaDialogo:
        clinica_doc = self._base.clinica_doc
        samu = self._base.config_doc.telefonos_emergencia.samu.numero
        if clinica_doc is None:
            respuesta = (
                "Puedo ayudarte con orientación preliminar sobre síntomas. "
                "¿Qué molestia presentas actualmente?"
            )
        elif tipo == "tarifas_seguros":
            c = clinica_doc.clinica
            respuesta = (
                f"Como asistente de orientación de {c.nombre_comercial} no cotizo tarifas "
                "ni informo sobre coberturas o seguros; esas consultas las resuelven "
                f"Admisión y Caja en la central {c.central_citas} o por WhatsApp "
                f"al {c.whatsapp_citas}. {c.nota_emergencia_ley}"
            )
        elif tipo == "medicamentos_diagnostico":
            c = clinica_doc.clinica
            respuesta = (
                "No puedo indicar dosis de medicamentos, recomendar automedicación, "
                "realizar diagnósticos ni interpretar exámenes o ECG; esa evaluación "
                "corresponde exclusivamente al médico. Si presentas dolor de pecho, "
                f"falta de aire o malestar intenso, acude a Emergencia {c.nombre_comercial} "
                f"({c.horario_emergencias}) o llama al {samu} (SAMU)."
            )
        elif tipo == "horarios_ubicacion":
            c = clinica_doc.clinica
            docs = ", ".join(c.documentos_cita)
            respuesta = (
                f"{c.denominacion_completa} ({c.ciudad}):\n"
                f"- Dirección: {c.direccion}\n"
                f"- Emergencias: {c.horario_emergencias} | Tópico 24 h: {c.topico_emergencias}\n"
                f"- Consulta externa: {c.horario_consulta_externa}\n"
                f"- Citas: central {c.central_citas} | WhatsApp {c.whatsapp_citas}\n"
                f"- Documentos para cita: {docs}.\n"
                f"{c.nota_emergencia_ley}"
            )
        else:
            c = clinica_doc.clinica
            unidades = "; ".join(clinica_doc.unidades_disponibles)
            examenes = "; ".join(clinica_doc.examenes_disponibles)
            respuesta = (
                f"{c.nombre_comercial} atiende emergencias cardiovasculares 24/7 y "
                "consulta externa especializada para adultos (18+ años):\n"
                f"- Unidades: {unidades}.\n"
                f"- Exámenes en sede: {examenes}.\n"
                "- Nota: en fase 1 no realiza cirugía a corazón abierto, cateterismo/"
                "hemodinamia ni resonancia cardiaca (se estabiliza y deriva con convenio). "
                f"Citas: {c.central_citas} | WhatsApp {c.whatsapp_citas}."
            )
        return self._respuesta(
            sesion,
            EstadoDialogo.RECOLECCION,
            respuesta,
            cambios,
            requiere_respuesta=True,
        )

    def _responder_fuera_de_dominio(
        self,
        area_excluida: str | None,
        es_menor_o_gestante: str | None,
        sesion: _Sesion,
        cambios: list[TransicionDialogo],
    ) -> RespuestaDialogo:
        clinica_doc = self._base.clinica_doc
        samu = self._base.config_doc.telefonos_emergencia.samu.numero
        nombre = clinica_doc.clinica.nombre_comercial if clinica_doc else "VitalCor"
        if es_menor_o_gestante in {"menor", "gestante"}:
            respuesta = (
                f"En {nombre} atendemos consulta externa de adultos (18 años o más). "
                "Si es una emergencia, la atenderemos y estabilizaremos de inmediato "
                "(Ley N.° 27604); para su control habitual te recomendamos acudir a un "
                "centro u hospital con pediatría u obstetricia."
            )
        elif clinica_doc is not None and area_excluida in clinica_doc.exclusiones:
            exc = clinica_doc.exclusiones[area_excluida]
            respuesta = (
                f"En {nombre} atendemos problemas del corazón y emergencias "
                f"cardiovasculares. Esa consulta corresponde a {exc.especialidad}; en "
                f"{nombre} no contamos con ese servicio, por lo que te sugiero acudir a "
                f"{exc.destino}. Si aparece dolor de pecho, falta de aire, desmayo o "
                f"cualquier peligro de vida, acude de inmediato a nuestra Unidad de "
                f"Emergencia 24/7 o llama al {samu} (SAMU)."
            )
        else:
            respuesta = (
                f"En {nombre} atendemos problemas del corazón y emergencias "
                "cardiovasculares. Por lo que describes, tu consulta corresponde a un "
                "centro de salud o a otra especialidad médica. Si aparece dolor de pecho, "
                f"falta de aire, desmayo o peligro de vida, llama al {samu} (SAMU) o "
                "acude a Emergencia."
            )
        return self._respuesta(
            sesion,
            EstadoDialogo.RECOLECCION,
            respuesta,
            cambios,
            requiere_respuesta=True,
        )

    def _mensaje_bienvenida(self) -> str:
        aviso = self._base.mensajes_doc.avisos_legales.inicio_conversacion.format(
            tel_samu=self._base.config_doc.telefonos_emergencia.samu.numero,
            tel_bomberos=self._base.config_doc.telefonos_emergencia.bomberos.numero,
        )
        return f"{aviso}\n\n¿Qué molestia o síntoma tienes hoy?"

    def _mensaje_emergencia(self, riesgo: ResultadoRiesgo, sesion: _Sesion) -> str:
        return self._nlg.generar(riesgo, self._sintomas_activos(sesion)).mensaje

    def _mensaje_orientacion(self, riesgo: ResultadoRiesgo, sesion: _Sesion) -> str:
        return self._nlg.generar(riesgo, self._sintomas_activos(sesion)).mensaje

    def _tipo_mensaje_no_clinico(self, mensaje: str) -> str:
        normalizado = _normalizar(mensaje)
        palabras = set(re.findall(r"\w+", normalizado))
        if not normalizado:
            return "vacio"
        if normalizado in _NO_SE:
            return "no_se"
        if palabras & {"hola", "holi", "buenos", "buenas", "saludos", "hey"}:
            return "saludo"
        if re.search(r"\b(?:me llamo|mi nombre es|soy)\s+[a-záéíóúüñ]+", normalizado):
            return "presentacion"
        if palabras & {"gracias", "agradecido", "agradecida"}:
            return "agradecimiento"
        if palabras & {"idiota", "estupido", "estupida", "tonto", "tonta", "imbecil"}:
            return "insulto"
        if any(
            frase in normalizado
            for frase in (
                "capital de",
                "quien es",
                "quien fue",
                "como programo",
                "codigo para",
                "receta de cocina",
                "clima de",
            )
        ):
            return "fuera_de_dominio"
        return "ilegible"

    def _respuesta_redireccion(self, tipo: str) -> str:
        if tipo == "saludo":
            return (
                "¡Hola! Puedo orientarte sobre síntomas, sin reemplazar a un profesional de salud."
            )
        if tipo == "presentacion":
            return (
                "¡Mucho gusto! Estoy lista para apoyarte con tu triaje preliminar en VitalCor. "
            )
        if tipo == "agradecimiento":
            return "De nada. Para continuar con la orientación, "
        if tipo == "insulto":
            return (
                "Entiendo que puedas estar frustrado; mantengamos la conversación "
                "enfocada en tu salud."
            )
        if tipo == "fuera_de_dominio":
            return "Puedo ayudar solo con orientación preliminar sobre síntomas de salud."
        if tipo == "no_se":
            return "No hay problema si no lo sabes; usaré la información disponible. "
        if tipo == "vacio":
            return "No recibí información en este turno. "
        return "No logré identificar información clínica clara. "

    def _prefijo_redireccion(self, mensaje: str) -> str:
        tipo = self._tipo_mensaje_no_clinico(mensaje)
        return self._respuesta_redireccion(tipo)

    def _respuesta_terminal(self, sesion: _Sesion) -> RespuestaDialogo:
        estado = sesion.estado
        respuesta = sesion.respuesta_final or (
            "La orientación ya finalizó. Si los síntomas empeoran, busca atención médica."
        )
        return self._respuesta(
            sesion,
            estado,
            respuesta,
            [],
            requiere_respuesta=False,
        )

    def _respuesta(
        self,
        sesion: _Sesion,
        estado: EstadoDialogo,
        texto: str,
        cambios: list[TransicionDialogo],
        *,
        requiere_respuesta: bool,
    ) -> RespuestaDialogo:
        return RespuestaDialogo(
            sesion_id=sesion.sesion_id,
            estado=estado,
            respuesta=texto,
            riesgo=sesion.riesgo,
            turnos=sesion.turnos,
            requiere_respuesta=requiere_respuesta,
            transiciones=cambios,
        )
