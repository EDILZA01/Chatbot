"""Segmentación de mensajes clínicos en cláusulas con offsets del texto original."""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from triaje.config_loader import DEFAULT_CONFIG_DIR, cargar_base_conocimiento
from triaje.preprocesamiento import quitar_tildes

logger = logging.getLogger(__name__)

_CONECTORES = (
    "sin embargo",
    "sino que",
    "además",
    "aunque",
    "también",
    "pero",
    "sino",
    "ni",
    "y",
)
_PUNTUACION_RE = re.compile(r"(?<!\d)[.,](?!\d)|[!?;:¿¡]+")
_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_VERBOS_COMUNES = {
    "ardía",
    "ardian",
    "duele",
    "duelen",
    "dolía",
    "dolian",
    "estoy",
    "está",
    "estaba",
    "están",
    "falta",
    "faltaba",
    "hinca",
    "hincha",
    "molesta",
    "parece",
    "pasó",
    "pasa",
    "siento",
    "sentí",
    "sentia",
    "tengo",
    "tenía",
    "tenia",
    "tiene",
    "tuve",
}


class Clausula(BaseModel):
    """Fragmento de una intervención y su posición exacta en el mensaje."""

    model_config = ConfigDict(frozen=True)

    id: int = Field(ge=0)
    texto: str
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    conector_previo: str | None = None
    predicado_heredado: str | None = None
    metodo: str = "reglas"


def _ruta_modelo(config_dir: Path | str) -> Path:
    config = cargar_base_conocimiento(config_dir)
    return Path(config_dir).resolve().parent / config.config_doc.modelos_locales.spacy_dir


@lru_cache(maxsize=2)
def _cargar_modelo(ruta: str) -> Any | None:
    """Carga el modelo español local; `None` activa el segmentador determinista."""
    try:
        import spacy

        return spacy.load(ruta, disable=["ner"])
    except (ImportError, OSError, ValueError):
        logger.warning("No se pudo cargar el modelo spaCy local; se usará segmentación por reglas.")
        return None


def _tokens_documento(texto: str, nlp: Any | None) -> tuple[list[tuple[str, int, int]], str]:
    if nlp is not None:
        doc = nlp(texto)
        return ([(token.text, token.idx, token.idx + len(token.text)) for token in doc], "spacy")
    return (
        [(match.group(), match.start(), match.end()) for match in _TOKEN_RE.finditer(texto)],
        "reglas",
    )


def _hallar_conectores(tokens: list[tuple[str, int, int]]) -> list[tuple[int, int, str]]:
    hallados: list[tuple[int, int, str]] = []
    palabras = [quitar_tildes(token.casefold()) for token, _, _ in tokens]
    i = 0
    while i < len(tokens):
        coincidencia: tuple[int, str] | None = None
        for conector in _CONECTORES:
            partes = conector.split()
            formas = [quitar_tildes(parte) for parte in partes]
            if palabras[i : i + len(formas)] == formas:
                # "y" no se considera conector dentro de tokens no alfabéticos.
                coincidencia = (len(formas), conector)
                break
        if coincidencia is None:
            i += 1
            continue
        cantidad, conector = coincidencia
        hallados.append((i, i + cantidad, conector))
        i += cantidad
    return hallados


def _limpiar_intervalo(texto: str, inicio: int, fin: int) -> tuple[int, int]:
    while inicio < fin and (texto[inicio].isspace() or texto[inicio] in ",.;:!?¿¡"):
        inicio += 1
    while fin > inicio and (texto[fin - 1].isspace() or texto[fin - 1] in ",.;:!?¿¡"):
        fin -= 1
    return inicio, fin


def _tiene_verbo(fragmento: str, nlp: Any | None) -> bool:
    if nlp is not None:
        return any(token.pos_ in {"VERB", "AUX"} for token in nlp(fragmento))
    palabras = {quitar_tildes(p.casefold()) for p in re.findall(r"\w+", fragmento)}
    return bool(palabras & {quitar_tildes(v) for v in _VERBOS_COMUNES}) or any(
        p.endswith(("aba", "aban", "ía", "ían", "é", "ó", "aron")) for p in palabras
    )


def _buscar_predicado(fragmento: str, nlp: Any | None) -> str | None:
    if nlp is not None:
        verbos = [token for token in nlp(fragmento) if token.pos_ in {"VERB", "AUX"}]
        cabeza = next(
            (token for token in verbos if token.dep_ in {"ROOT", "conj"}),
            verbos[0] if verbos else None,
        )
        return cabeza.lemma_.casefold() if cabeza is not None else None
    for palabra in re.findall(r"\w+", fragmento.casefold()):
        if quitar_tildes(palabra) in {quitar_tildes(v) for v in _VERBOS_COMUNES}:
            return palabra
    return None


def segmentar_clausulas(
    texto: str,
    *,
    nlp: Any | None = None,
    config_dir: Path | str = DEFAULT_CONFIG_DIR,
) -> list[Clausula]:
    """Divide por puntuación y conectores; preserva spans originales y marca elipsis.

    Si no se inyecta un `nlp`, se intenta cargar el modelo local `es_core_news_md`.
    La tokenización/reglas deterministas se usan cuando spaCy o el modelo no están
    disponibles. La segmentación por conectores no depende de la puntuación.
    """
    if not texto.strip():
        return []
    motor = nlp if nlp is not None else _cargar_modelo(str(_ruta_modelo(config_dir)))
    tokens, metodo = _tokens_documento(texto, motor)
    conectores = _hallar_conectores(tokens)

    # Los límites de puntuación separan alcance; los conectores se conservan como
    # metadato de la cláusula derecha (en particular "ni" y "sino").
    limites: list[tuple[int, int, str | None]] = []
    cursor = 0
    conector_pendiente: str | None = None
    puntuaciones = list(_PUNTUACION_RE.finditer(texto))
    eventos: list[tuple[int, int, str]] = [
        (match.start(), match.end(), "puntuacion") for match in puntuaciones
    ]
    eventos.extend(
        (tokens[inicio][1], tokens[fin - 1][2], conector) for inicio, fin, conector in conectores
    )
    eventos.sort(key=lambda evento: (evento[0], evento[1]))

    for inicio, fin, tipo in eventos:
        if inicio < cursor:
            continue
        limpio_inicio, limpio_fin = _limpiar_intervalo(texto, cursor, inicio)
        if limpio_inicio < limpio_fin:
            limites.append((limpio_inicio, limpio_fin, conector_pendiente))
        cursor = fin
        conector_pendiente = None if tipo == "puntuacion" else tipo

    limpio_inicio, limpio_fin = _limpiar_intervalo(texto, cursor, len(texto))
    if limpio_inicio < limpio_fin:
        limites.append((limpio_inicio, limpio_fin, conector_pendiente))

    # Conectores iniciales no generan una cláusula vacía; permanecen asociados a
    # la primera cláusula para que "ni fiebre" conserve su polaridad.
    if eventos and eventos[0][0] == 0 and eventos[0][2] != "puntuacion" and limites:
        limites[0] = (limites[0][0], limites[0][1], eventos[0][2])

    salida: list[Clausula] = []
    predicado_anterior: str | None = None
    for inicio, fin, conector in limites:
        fragmento = texto[inicio:fin]
        verbo_presente = _tiene_verbo(fragmento, motor)
        predicado = _buscar_predicado(fragmento, motor)
        heredado = None if verbo_presente else predicado_anterior
        salida.append(
            Clausula(
                id=len(salida),
                texto=fragmento,
                start_char=inicio,
                end_char=fin,
                conector_previo=conector,
                predicado_heredado=heredado,
                metodo=metodo,
            )
        )
        if predicado:
            predicado_anterior = predicado
        elif heredado:
            predicado_anterior = heredado
    return salida


__all__ = ["Clausula", "segmentar_clausulas"]
