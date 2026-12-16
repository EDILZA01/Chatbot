"""Perturbaciones sintéticas reproducibles para evaluar robustez ortográfica."""

from __future__ import annotations

import hashlib
import random
import re
import unicodedata
from dataclasses import dataclass

_REEMPLAZOS_TECLEO = (
    (re.compile(r"\bfiebre\b", re.I), "fievre"),
    (re.compile(r"\bcabeza\b", re.I), "cabesa"),
    (re.compile(r"\bpecho\b", re.I), "pechi"),
    (re.compile(r"\bcorazón\b", re.I), "corason"),
    (re.compile(r"\bdolor\b", re.I), "dolol"),
    (re.compile(r"\bgarganta\b", re.I), "gargant"),
    (re.compile(r"\brespirar\b", re.I), "rrespirar"),
)
_ABREVIATURAS = (
    (re.compile(r"\bporque\b", re.I), "xq"),
    (re.compile(r"\btambién\b", re.I), "tmb"),
    (re.compile(r"\bpor favor\b", re.I), "xfa"),
)
_PROTEGIDAS = {
    "no",
    "ni",
    "sin",
    "nunca",
    "pero",
    "sino",
    "si",
    "sí",
    "ya",
    "nada",
    "tampoco",
}


@dataclass(frozen=True)
class ResultadoRuido:
    texto: str
    operaciones: tuple[str, ...]


def _perder_tildes(texto: str) -> str:
    protegido = texto.replace("ñ", "\ue000").replace("Ñ", "\ue001")
    normalizado = unicodedata.normalize("NFD", protegido)
    sin_marcas = "".join(
        caracter for caracter in normalizado if unicodedata.category(caracter) != "Mn"
    )
    return sin_marcas.replace("\ue000", "ñ").replace("\ue001", "Ñ")


def _error_tecleo(texto: str) -> str:
    for patron, reemplazo in _REEMPLAZOS_TECLEO:
        modificado, cantidad = patron.subn(reemplazo, texto, count=1)
        if cantidad:
            return modificado
    return texto


def _repetir_letra(texto: str, rng: random.Random) -> str:
    tokens = list(re.finditer(r"\b[\wáéíóúüñ]{5,}\b", texto, flags=re.I))
    candidatos = [
        token
        for token in tokens
        if token.group().casefold() not in _PROTEGIDAS
        and any(caracter.isalpha() for caracter in token.group())
    ]
    if not candidatos:
        return texto
    token = rng.choice(candidatos)
    letras = [i for i, caracter in enumerate(token.group()) if caracter.isalpha()]
    if not letras:
        return texto
    posicion = rng.choice(letras)
    palabra = token.group()
    alterada = palabra[:posicion] + palabra[posicion] + palabra[posicion:]
    return texto[: token.start()] + alterada + texto[token.end() :]


def _estilo_dictado(texto: str) -> str:
    if re.search(r"[,.!?;:]", texto):
        return re.sub(r"([,.!?;:])", r" eh \1", texto, count=1)
    return f"{texto} eh"


_OPERACIONES = (
    "tecleo",
    "sin_tildes",
    "sin_puntuacion",
    "letra_repetida",
    "abreviaturas",
    "dictado",
)


def aplicar_ruido(texto: str, *, caso_id: str, semilla: int = 20261215) -> ResultadoRuido:
    """Aplica entre una y cuatro perturbaciones estables por ID de caso."""
    digest = hashlib.sha256(f"{semilla}:{caso_id}".encode()).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    inicio = digest[8] % len(_OPERACIONES)
    cantidad = 1 + digest[9] % 4
    elegidas = [_OPERACIONES[(inicio + i) % len(_OPERACIONES)] for i in range(cantidad)]
    resultado = texto
    aplicadas: list[str] = []
    for operacion in elegidas:
        anterior = resultado
        if operacion == "tecleo":
            resultado = _error_tecleo(resultado)
        elif operacion == "sin_tildes":
            resultado = _perder_tildes(resultado)
        elif operacion == "sin_puntuacion":
            resultado = re.sub(r"[¿?¡!,.;:]", "", resultado)
        elif operacion == "letra_repetida":
            resultado = _repetir_letra(resultado, rng)
        elif operacion == "abreviaturas":
            for patron, reemplazo in _ABREVIATURAS:
                resultado, cantidad_cambios = patron.subn(reemplazo, resultado, count=1)
                if cantidad_cambios:
                    break
        elif operacion == "dictado":
            resultado = _estilo_dictado(resultado)
        if resultado != anterior:
            aplicadas.append(operacion)
    return ResultadoRuido(texto=resultado, operaciones=tuple(aplicadas))
