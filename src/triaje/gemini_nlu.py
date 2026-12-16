"""Intérprete NLU estructurado opcional con la API de Gemini.

Solo normaliza lenguaje natural a IDs clínicos existentes en la base de
conocimiento, clasifica intención/dominio de VitalCor y, únicamente para mensajes
no clínicos (saludos, presentaciones, dudas sobre el proceso o temas ajenos),
redacta una respuesta breve acotada al triaje. Nunca decide el nivel de riesgo.
"""

from __future__ import annotations

import http.client
import json
import logging
import os
import re
import threading
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from triaje.asercion import EstadoAsercion
from triaje.config_loader import BaseConocimientoTriaje
from triaje.extraccion import MencionExtraida

_LOGGER = logging.getLogger("triaje.gemini_nlu")
_DEFAULT_MODEL = "gemini-3.5-flash-lite"
_GEMINI_HOST = "generativelanguage.googleapis.com"
_TIMEOUT_SECONDS = 6.0
_MAX_RESPUESTA_CONVERSACIONAL = 360

_PATRON_PROHIBIDO_RE = re.compile(
    r"(?:"
    r"\b\d+\s*(?:mg|ml|mcg|g|tabletas?|pastillas?|gotas?|c[aá]psulas?)\b"
    r"|\b(?:s/|usd|\$)\s*\d+"
    r"|\b\d+\s*soles\b"
    r"|\b(?:tienes un infarto|te diagnostico|tu diagn[oó]stico es)\b"
    r"|\b(?:toma|tómate|tome|administra|inyecta)\s+(?:aspirina|paracetamol|ibuprofeno|losart[aá]n|enalapril|amoxicilina)\b"
    r")",
    re.IGNORECASE,
)

_CONN_LOCK = threading.Lock()
_HTTPS_CONN: http.client.HTTPSConnection | None = None

TipoIntencion = Literal[
    "sintoma",
    "consulta_clinica",
    "presentacion",
    "fuera_de_tema",
    "ninguno",
    "saludo",
    "no_entendido",
]
TipoConsultaInfo = Literal[
    "horarios_ubicacion",
    "servicios_examenes",
    "tarifas_seguros",
    "medicamentos_diagnostico",
]
TipoGrupoEspecial = Literal["menor", "gestante"]


class _ConceptoGemini(BaseModel):
    model_config = ConfigDict(extra="ignore")

    concepto: str
    asercion: EstadoAsercion = EstadoAsercion.PRESENTE
    sujeto: str = "usuario"


class _PayloadGemini(BaseModel):
    model_config = ConfigDict(extra="ignore")

    intencion: TipoIntencion = "no_entendido"
    conceptos: list[_ConceptoGemini] = Field(default_factory=list)
    emergencia_no_catalogada: bool = False
    fuera_de_dominio: bool = False
    area_excluida: str | None = None
    consulta_informativa: TipoConsultaInfo | None = None
    es_menor_o_gestante: TipoGrupoEspecial | None = None
    respuesta_conversacional: str | None = None


class ResultadoGeminiNLU(BaseModel):
    """Resultado validado y filtrado contra el catálogo clínico local."""

    model_config = ConfigDict(frozen=True)

    intencion: TipoIntencion
    menciones: list[MencionExtraida]
    emergencia_no_catalogada: bool = False
    fuera_de_dominio: bool = False
    area_excluida: str | None = None
    consulta_informativa: TipoConsultaInfo | None = None
    es_menor_o_gestante: TipoGrupoEspecial | None = None
    respuesta_conversacional: str | None = None


@lru_cache(maxsize=4)
def _bloque_catalogo(
    banderas_tuple: tuple[tuple[str, str], ...],
    sintomas_tuple: tuple[tuple[str, str], ...],
    areas_tuple: tuple[str, ...],
) -> str:
    banderas = "\n".join(f"- {cid}: {nombre}" for cid, nombre in banderas_tuple)
    sintomas = "\n".join(f"- {cid}: {nombre}" for cid, nombre in sintomas_tuple)
    areas = ", ".join(areas_tuple)
    return (
        "Eres el clasificador NLU y asistente de bienvenida de VitalCor (Clínica "
        "Cardiovascular del Altiplano, Puno).\n"
        "Tu tarea es devolver SOLO JSON válido.\n"
        "Reglas:\n"
        "1. Usa únicamente IDs exactos de las listas; no inventes IDs.\n"
        "2. Si describe una emergencia grave no cubierta por un ID (atropello, fractura "
        "expuesta, trauma severo, quemadura, parto inminente, intoxicación), marca "
        "emergencia_no_catalogada=true y NO lo marques como fuera_de_dominio.\n"
        "3. ZONAS GRISES: si puede ser cardiaco (acidez con sudoración/fatiga, mareo, "
        "hinchazón de piernas, dolor de espalda intenso/brusco, falta de aire), NO lo "
        "marques como fuera_de_dominio.\n"
        "4. Si es un cuadro NO emergente y NO cardiovascular (ej. dolor dental, fractura "
        "simple, esguince, dolor de pie, acné, gripe leve), marca fuera_de_dominio=true "
        f"y elige area_excluida entre: {areas}.\n"
        "5. Si pregunta horarios, dirección, citas o teléfonos usa "
        "consulta_informativa='horarios_ubicacion'; si pregunta exámenes/servicios usa "
        "'servicios_examenes'; si pregunta precios/seguros usa 'tarifas_seguros'; si pide "
        "dosis, medicamentos o interpretar resultados usa 'medicamentos_diagnostico'.\n"
        "6. Si menciona un menor de 18 años o una gestante, indica es_menor_o_gestante.\n"
        "7. Si NO hay síntomas, NO es fuera_de_dominio ni consulta_informativa (ej. se "
        "presenta 'me llamo Edilza', saluda, agradece, expresa miedo o habla de un tema "
        "ajeno), redacta respuesta_conversacional en 1 o 2 oraciones cordiales, dentro "
        "del rol de VitalCor, guiando amablemente hacia la pregunta pendiente del triaje. "
        "PROHIBIDO dar diagnósticos, dosis, medicamentos, precios o seguir charla ajena.\n"
        "8. asercion válida: PRESENTE, NEGADO, INCIERTO, PASADO, HIPOTETICO, OTRA_PERSONA.\n\n"
        f"BANDERAS ROJAS:\n{banderas}\n\n"
        f"SÍNTOMAS:\n{sintomas}\n\n"
        "Esquema JSON esperado:\n"
        '{"intencion":"sintoma|consulta_clinica|presentacion|fuera_de_tema|ninguno|saludo|no_entendido",'
        '"conceptos":[{"concepto":"ID","asercion":"PRESENTE","sujeto":"usuario"}],'
        '"emergencia_no_catalogada":false,"fuera_de_dominio":false,'
        '"area_excluida":null,"consulta_informativa":null,"es_menor_o_gestante":null,'
        '"respuesta_conversacional":null}'
    )


def _construir_prompt(
    mensaje: str,
    base: BaseConocimientoTriaje,
    pregunta_pendiente: str | None = None,
) -> str:
    banderas_tuple = tuple((b.id, b.nombre) for b in base.banderas_rojas)
    sintomas_tuple = tuple((s.id, s.nombre) for s in base.sintomas)
    areas_tuple = (
        tuple(sorted(base.clinica_doc.exclusiones))
        if base.clinica_doc is not None
        else (
            "medicina_general",
            "traumatologia",
            "odontologia",
            "dermatologia",
            "otra_especialidad",
        )
    )
    catalogo = _bloque_catalogo(banderas_tuple, sintomas_tuple, areas_tuple)
    contexto_pregunta = (
        f"\nPregunta pendiente del triaje: {pregunta_pendiente}"
        if pregunta_pendiente
        else "\nPregunta pendiente del triaje: ¿Qué molestia o síntoma tienes hoy?"
    )
    return f"{catalogo}{contexto_pregunta}\nMensaje del usuario: {mensaje}"


def _filtrar_respuesta_conversacional(texto: str | None) -> str | None:
    if not texto:
        return None
    limpio = " ".join(texto.split()).strip()
    if not limpio or len(limpio) > _MAX_RESPUESTA_CONVERSACIONAL:
        return None
    if _PATRON_PROHIBIDO_RE.search(limpio):
        _LOGGER.warning("Respuesta conversacional bloqueada por filtro anti-alucinación.")
        return None
    return limpio


def _llamar_gemini_api(prompt: str, api_key: str, model: str) -> str | None:
    global _HTTPS_CONN
    ruta = f"/v1beta/models/{model}:generateContent?key={api_key}"
    cuerpo = json.dumps(
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 350,
                "responseMimeType": "application/json",
            },
        }
    ).encode("utf-8")
    cabeceras = {"Content-Type": "application/json", "Connection": "keep-alive"}

    with _CONN_LOCK:
        for intento in range(2):
            try:
                if _HTTPS_CONN is None:
                    _HTTPS_CONN = http.client.HTTPSConnection(
                        _GEMINI_HOST, timeout=_TIMEOUT_SECONDS
                    )
                _HTTPS_CONN.request("POST", ruta, body=cuerpo, headers=cabeceras)
                resp = _HTTPS_CONN.getresponse()
                crudo = resp.read().decode("utf-8")
                if resp.status >= 400:
                    _LOGGER.warning(
                        "Gemini NLU devolvió HTTP %s; se usa respaldo local.",
                        resp.status,
                    )
                    return None
                datos = json.loads(crudo)
                break
            except (http.client.HTTPException, TimeoutError, OSError, json.JSONDecodeError) as exc:
                if _HTTPS_CONN is not None:
                    _HTTPS_CONN.close()
                    _HTTPS_CONN = None
                if intento == 1:
                    _LOGGER.warning(
                        "Fallo al consultar Gemini NLU (%s); se usa respaldo local.",
                        type(exc).__name__,
                    )
                    return None
        else:
            return None

    candidatos = datos.get("candidates")
    if not isinstance(candidatos, list) or not candidatos:
        return None
    partes = candidatos[0].get("content", {}).get("parts", [])
    if not isinstance(partes, list) or not partes:
        return None
    texto = partes[0].get("text")
    return texto if isinstance(texto, str) else None


def interpretar_con_gemini(
    mensaje: str,
    base: BaseConocimientoTriaje,
    *,
    pregunta_pendiente: str | None = None,
) -> ResultadoGeminiNLU | None:
    """Interpreta un mensaje libre con Gemini y filtra la salida contra el catálogo."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key or not mensaje.strip():
        return None

    model = os.environ.get("GEMINI_MODEL", _DEFAULT_MODEL).strip() or _DEFAULT_MODEL
    prompt = _construir_prompt(mensaje, base, pregunta_pendiente=pregunta_pendiente)
    texto_json = _llamar_gemini_api(prompt, api_key, model)
    if not texto_json:
        return None

    try:
        payload = _PayloadGemini.model_validate_json(texto_json)
    except ValidationError:
        _LOGGER.warning("Respuesta JSON inválida de Gemini NLU; descartada por filtro.")
        return None

    nombres_por_id = {bandera.id: bandera.nombre for bandera in base.banderas_rojas}
    nombres_por_id.update({sintoma.id: sintoma.nombre for sintoma in base.sintomas})
    ids_banderas = {bandera.id for bandera in base.banderas_rojas}

    menciones_filtradas: list[MencionExtraida] = []
    vistos: set[tuple[str, str]] = set()
    for item in payload.conceptos:
        nombre_concepto = nombres_por_id.get(item.concepto)
        if nombre_concepto is None:
            continue
        sujeto = item.sujeto.strip() or "usuario"
        clave = (item.concepto, sujeto)
        if clave in vistos:
            continue
        vistos.add(clave)
        es_bandera = item.concepto in ids_banderas
        menciones_filtradas.append(
            MencionExtraida(
                concepto=item.concepto,
                nombre_concepto=nombre_concepto,
                tipo="bandera_roja" if es_bandera else "sintoma",
                texto_original=mensaje,
                offset=0,
                start_char=0,
                end_char=len(mensaje),
                clausula_id=0,
                asercion=item.asercion,
                sujeto=sujeto,
                confianza=0.88 if es_bandera else 0.85,
                capa="semantica",
                requiere_confirmacion=False,
                traza=[],
            )
        )

    exclusiones_validas = (
        set(base.clinica_doc.exclusiones) if base.clinica_doc is not None else set()
    )
    area_excluida = (
        payload.area_excluida
        if payload.area_excluida in exclusiones_validas
        else ("otra_especialidad" if payload.fuera_de_dominio else None)
    )
    fuera_de_dominio = payload.fuera_de_dominio and not payload.emergencia_no_catalogada

    respuesta_conv = None
    if (
        not menciones_filtradas
        and not payload.emergencia_no_catalogada
        and not fuera_de_dominio
        and payload.consulta_informativa is None
        and payload.es_menor_o_gestante is None
    ):
        respuesta_conv = _filtrar_respuesta_conversacional(payload.respuesta_conversacional)

    return ResultadoGeminiNLU(
        intencion=payload.intencion,
        menciones=menciones_filtradas,
        emergencia_no_catalogada=payload.emergencia_no_catalogada,
        fuera_de_dominio=fuera_de_dominio,
        area_excluida=area_excluida,
        consulta_informativa=payload.consulta_informativa,
        es_menor_o_gestante=payload.es_menor_o_gestante,
        respuesta_conversacional=respuesta_conv,
    )
