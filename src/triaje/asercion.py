"""Detección determinista del estado de aserción de menciones clínicas."""

from __future__ import annotations

import re
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from triaje.clausulas import Clausula, segmentar_clausulas
from triaje.config_loader import (
    DEFAULT_CONFIG_DIR,
    BaseConocimientoTriaje,
    cargar_base_conocimiento,
)
from triaje.preprocesamiento import TokenPreprocesado, preprocesar, quitar_tildes


class EstadoAsercion(StrEnum):
    """Polaridad/temporalidad detectada para una mención."""

    PRESENTE = "PRESENTE"
    NEGADO = "NEGADO"
    INCIERTO = "INCIERTO"
    PASADO = "PASADO"
    HIPOTETICO = "HIPOTÉTICO"
    OTRA_PERSONA = "OTRA_PERSONA"


class MencionClinica(BaseModel):
    """Mención clínica con offsets, sujeto y estado de aserción."""

    model_config = ConfigDict(frozen=True)

    concepto: str
    nombre_concepto: str
    texto_original: str
    offset: int = Field(ge=0)
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    asercion: EstadoAsercion
    clausula_id: int = Field(ge=0)
    sujeto: str
    confianza: float = Field(ge=0.0, le=1.0)
    tipo: Literal["sintoma", "bandera_roja", "parte_cuerpo", "inferencia"]
    parte_cuerpo: str | None = None
    intensidad: str | None = None
    vinculado_a: str | None = None
    relacion: str | None = None


class ResultadoAsercion(BaseModel):
    """Resultado completo del análisis de menciones y cláusulas."""

    model_config = ConfigDict(frozen=True)

    texto_original: str
    clausulas: list[Clausula]
    menciones: list[MencionClinica]
    motor_segmentacion: Literal["spacy", "reglas"]


class _Concepto:
    def __init__(
        self,
        concepto: str,
        nombre: str,
        expresiones: list[str],
        tipo: Literal["sintoma", "bandera_roja", "parte_cuerpo"],
        parte_cuerpo: str | None = None,
        confianza: float = 0.96,
        correcciones: dict[str, str] | None = None,
    ) -> None:
        self.concepto = concepto
        self.nombre = nombre
        self.tipo = tipo
        self.parte_cuerpo = parte_cuerpo
        self.confianza = confianza
        self.expresiones: set[tuple[str, ...]] = set()
        mapa = {
            quitar_tildes(origen.casefold()): quitar_tildes(destino.casefold())
            for origen, destino in (correcciones or {}).items()
        }
        for expresion in expresiones:
            partes = [quitar_tildes(p.casefold()) for p in re.findall(r"\w+", expresion)]
            if partes:
                self.expresiones.add(tuple(partes))
                self.expresiones.add(tuple(mapa.get(parte, parte) for parte in partes))


def _armar_lexico(base: BaseConocimientoTriaje) -> list[_Concepto]:
    conceptos: list[_Concepto] = []
    correcciones = base.preprocesamiento_doc.errores_frecuentes_directos
    for sintoma in base.sintomas:
        conceptos.append(
            _Concepto(
                sintoma.id,
                sintoma.nombre,
                sintoma.todas_las_expresiones(),
                "sintoma",
                sintoma.parte_cuerpo,
                correcciones=correcciones,
            )
        )
    for bandera in base.banderas_rojas:
        conceptos.append(
            _Concepto(
                bandera.id,
                bandera.nombre,
                bandera.todas_las_expresiones(),
                "bandera_roja",
                confianza=bandera.confianza_minima,
                correcciones=correcciones,
            )
        )
    for parte in base.partes_cuerpo:
        conceptos.append(
            _Concepto(
                f"PARTE_{parte.id.upper()}",
                parte.nombre,
                [parte.nombre, *parte.sinonimos_coloquiales],
                "parte_cuerpo",
                parte.id,
                correcciones=correcciones,
            )
        )
    # Las expresiones largas prevalecen para no emitir varias coincidencias
    # solapadas del mismo concepto.
    conceptos.sort(
        key=lambda concepto: max(map(len, concepto.expresiones), default=0), reverse=True
    )
    return conceptos


def _tokens_alfabeticos(
    tokens: list[TokenPreprocesado],
    clausula: Clausula,
) -> list[TokenPreprocesado]:
    return [
        token
        for token in tokens
        if token.tipo == "palabra"
        and token.start_char >= clausula.start_char
        and token.end_char <= clausula.end_char
    ]


def _coincidencias(
    palabras: list[TokenPreprocesado],
    lexico: list[_Concepto],
) -> list[tuple[_Concepto, int, int]]:
    claves = [quitar_tildes(token.texto_normalizado.casefold()) for token in palabras]
    halladas: list[tuple[_Concepto, int, int]] = []
    for concepto in lexico:
        spans: list[tuple[int, int]] = []
        for expresion in concepto.expresiones:
            ancho = len(expresion)
            for inicio in range(0, len(claves) - ancho + 1):
                if tuple(claves[inicio : inicio + ancho]) != expresion:
                    continue
                fin = inicio + ancho
                if any(
                    inicio < fin_anterior and inicio_anterior < fin
                    for inicio_anterior, fin_anterior in spans
                ):
                    continue
                spans.append((inicio, fin))
                halladas.append((concepto, inicio, fin))
    return sorted(halladas, key=lambda match: (match[1], -(match[2] - match[1])))


def _contiene_frase(texto: str, frases: tuple[str, ...] | list[str]) -> bool:
    normalizado = quitar_tildes(texto.casefold())
    return any(
        re.search(rf"(?<!\w){re.escape(quitar_tildes(frase.casefold()))}(?!\w)", normalizado)
        for frase in frases
    )


def _estado_mencion(
    texto: str,
    clausula: Clausula,
    palabras: list[TokenPreprocesado],
    inicio: int,
    fin: int,
    *,
    negacion_aditiva: bool,
    estado_aditivo: EstadoAsercion | None,
    sujeto_aditivo: str | None,
) -> EstadoAsercion:
    fragmento = texto[clausula.start_char : clausula.end_char]
    frase_previa = " ".join(
        token.texto_normalizado for token in palabras[max(0, inicio - 5) : inicio]
    )
    frase_posterior = " ".join(token.texto_normalizado for token in palabras[fin : fin + 2])
    ventana_original = " ".join(
        token.texto_original.casefold() for token in palabras[max(0, inicio - 5) : inicio]
    )

    marcadores_otro = (
        "mi mamá",
        "mi mama",
        "mi papá",
        "mi papa",
        "mi hijo",
        "mi hija",
        "mi bebé",
        "mi bebe",
        "mi abuelo",
        "mi abuela",
        "mi esposo",
        "mi esposa",
        "mi hermano",
        "mi hermana",
        "un familiar",
        "mi vecino",
    )
    marcador_sujeto = next(
        (marcador for marcador in marcadores_otro if _contiene_frase(fragmento, (marcador,))),
        None,
    )
    es_otra_persona = marcador_sujeto is not None or sujeto_aditivo is not None

    incertidumbre = (
        "creo que",
        "tal vez",
        "quizás",
        "quizas",
        "como que",
        "a veces",
        "parece",
        "posiblemente",
        "a lo mejor",
        "no sé si",
        "no se si",
        "no estoy seguro",
        "no estoy segura",
    )
    if _contiene_frase(frase_previa, incertidumbre) or _contiene_frase(fragmento, ("a veces",)):
        return EstadoAsercion.INCIERTO

    afirmacion_contrastiva = clausula.conector_previo in {"pero", "aunque", "sin embargo"} and bool(
        re.match(
            r"\s*s[ií]\s+(?:tengo|tiene|siento|siente|presento|presenta|"
            r"me\s+duele|me\s+falta|hay)\b",
            fragmento,
            re.I,
        )
    )
    condicionales = ("por si acaso", "en caso de que", "si me llega a", "si llego a")
    si_condicional = bool(re.search(r"(?<!\w)si(?!\w)", fragmento, re.I)) and not (
        afirmacion_contrastiva
    )
    if _contiene_frase(fragmento, condicionales) or si_condicional:
        return EstadoAsercion.HIPOTETICO

    pasado = (
        "ayer",
        "anteayer",
        "la semana pasada",
        "el mes pasado",
        "hace un mes",
        "hace meses",
        "hace años",
        "ya se me pasó",
        "ya se me paso",
        "me dolía",
        "me dolia",
        "tenía",
        "tenia",
        "tuve",
        "estuve",
        "antes tenía",
        "antes tenia",
    )
    fragmento_sin_inicio_en_curso = re.sub(
        r"\bdesde\s+(?:ayer|anteayer|hace\s+\d+\s+\w+)\b",
        " ",
        quitar_tildes(fragmento.casefold()),
    )
    if _contiene_frase(fragmento_sin_inicio_en_curso, pasado):
        return EstadoAsercion.PASADO

    afirmacion_explicita = afirmacion_contrastiva or any(
        token.texto_original.casefold() in {"sí", "si"} and token.texto_original.casefold() == "sí"
        for token in palabras[max(0, inicio - 5) : inicio]
    )
    doble_negacion = bool(
        re.search(r"\bno\s+es\s+que\s+no\b", quitar_tildes(fragmento.casefold()))
        or re.search(r"\bno\s+quiere\s+decir\s+que\s+no\b", quitar_tildes(fragmento.casefold()))
    )
    if afirmacion_explicita or doble_negacion:
        return EstadoAsercion.OTRA_PERSONA if es_otra_persona else EstadoAsercion.PRESENTE

    negadores_previos = (
        "no",
        "ni",
        "nunca",
        "jamás",
        "jamas",
        "sin",
        "tampoco",
        "ningún",
        "ningun",
        "ninguna",
    )
    negacion_previa = _contiene_frase(ventana_original, negadores_previos)
    negacion_post = _contiene_frase(frase_posterior, ("no", "tampoco", "para nada", "en absoluto"))
    if negacion_previa or negacion_post or negacion_aditiva or clausula.conector_previo == "ni":
        return EstadoAsercion.NEGADO
    if estado_aditivo is not None:
        if es_otra_persona and estado_aditivo in {
            EstadoAsercion.PRESENTE,
            EstadoAsercion.OTRA_PERSONA,
        }:
            return EstadoAsercion.OTRA_PERSONA
        return estado_aditivo
    if es_otra_persona:
        return EstadoAsercion.OTRA_PERSONA
    return EstadoAsercion.PRESENTE


def _sujeto(
    texto: str,
    clausula: Clausula,
    estado: EstadoAsercion,
    sujeto_aditivo: str | None = None,
) -> str:
    fragmento = quitar_tildes(texto[clausula.start_char : clausula.end_char].casefold())
    marcadores = (
        "mi mama",
        "mi papa",
        "mi hijo",
        "mi hija",
        "mi bebe",
        "mi abuelo",
        "mi abuela",
        "mi esposo",
        "mi esposa",
        "mi hermano",
        "mi hermana",
        "un familiar",
        "mi vecino",
    )
    marcador = next((m for m in marcadores if m in fragmento), None)
    if marcador:
        return marcador
    if sujeto_aditivo:
        return sujeto_aditivo
    return "tercero" if estado == EstadoAsercion.OTRA_PERSONA else "usuario"


def _intensidad(
    palabras: list[TokenPreprocesado],
    inicio: int,
    fin: int,
    modificadores: dict[str, list[str]],
) -> str | None:
    ventana = " ".join(
        quitar_tildes(token.texto_normalizado.casefold())
        for token in palabras[max(0, inicio - 3) : min(len(palabras), fin + 3)]
    )
    for nivel in ("alta", "media", "baja"):
        if any(_contiene_frase(ventana, (termino,)) for termino in modificadores.get(nivel, [])):
            return nivel
    return None


def analizar_aserciones(
    texto: str,
    *,
    base: BaseConocimientoTriaje | None = None,
    config_dir: Path | str = DEFAULT_CONFIG_DIR,
    nlp: object | None = None,
) -> ResultadoAsercion:
    """Extrae menciones configuradas y asigna estado, sujeto y offsets originales."""
    conocimiento = base if base is not None else cargar_base_conocimiento(config_dir)
    preprocesado = preprocesar(texto)
    clausulas = segmentar_clausulas(texto, nlp=nlp, config_dir=config_dir)
    lexico = _armar_lexico(conocimiento)
    modificadores = {
        nivel: getattr(conocimiento.modificadores_doc.cuantificadores_intensidad, nivel)
        for nivel in ("alta", "media", "baja")
    }
    menciones: list[MencionClinica] = []
    negacion_aditiva = False
    ultima_anatomia_positiva: str | None = None
    ultima_anatomia_negada: str | None = None
    estado_aditivo: EstadoAsercion | None = None
    sujeto_aditivo: str | None = None

    for clausula in clausulas:
        if clausula.conector_previo in {
            "pero",
            "aunque",
            "sin embargo",
            "sino",
            "sino que",
        }:
            estado_aditivo = None
            sujeto_aditivo = None
            negacion_aditiva = False
        palabras = _tokens_alfabeticos(preprocesado.tokens, clausula)
        coincidencias = _coincidencias(palabras, lexico)
        nuevas: list[MencionClinica] = []
        usadas: set[tuple[str, int, int]] = set()
        for concepto, inicio, fin in coincidencias:
            clave = (concepto.concepto, inicio, fin)
            if clave in usadas:
                continue
            # Evita duplicar el mismo síntoma como parte anatómica cuando la
            # expresión clínica ya lo contiene ("me duele la cabeza").
            if concepto.tipo == "parte_cuerpo" and any(
                otro.tipo != "parte_cuerpo"
                and otro.parte_cuerpo == concepto.parte_cuerpo
                and ini <= inicio
                and fin <= fin_otro
                for otro, ini, fin_otro in coincidencias
            ):
                continue
            estado = _estado_mencion(
                texto,
                clausula,
                palabras,
                inicio,
                fin,
                negacion_aditiva=negacion_aditiva and clausula.conector_previo in {"y", "también"},
                estado_aditivo=(
                    estado_aditivo if clausula.conector_previo in {"y", "también", "ni"} else None
                ),
                sujeto_aditivo=(
                    sujeto_aditivo if clausula.conector_previo in {"y", "también", "ni"} else None
                ),
            )
            token_inicio = palabras[inicio]
            token_fin = palabras[fin - 1]
            original = texto[token_inicio.start_char : token_fin.end_char]
            confianza = concepto.confianza
            if any(token.fue_corregido for token in palabras[inicio:fin]):
                confianza = min(confianza, 0.90)
            mencion = MencionClinica(
                concepto=concepto.concepto,
                nombre_concepto=concepto.nombre,
                texto_original=original,
                offset=token_inicio.start_char,
                start_char=token_inicio.start_char,
                end_char=token_fin.end_char,
                asercion=estado,
                clausula_id=clausula.id,
                sujeto=_sujeto(texto, clausula, estado, sujeto_aditivo),
                confianza=confianza,
                tipo=concepto.tipo,
                parte_cuerpo=concepto.parte_cuerpo,
                intensidad=_intensidad(palabras, inicio, fin, modificadores),
            )
            nuevas.append(mencion)
            usadas.add(clave)
            if concepto.tipo == "parte_cuerpo":
                if estado in {EstadoAsercion.PRESENTE, EstadoAsercion.INCIERTO}:
                    ultima_anatomia_positiva = concepto.parte_cuerpo
                elif estado == EstadoAsercion.NEGADO:
                    ultima_anatomia_negada = concepto.parte_cuerpo

        # La elipsis coordinada "tengo fiebre y el corazón" omite el síntoma,
        # pero el argumento bajo un predicado clínico afirmativo es una mención.
        if (
            clausula.predicado_heredado
            and clausula.conector_previo in {"y", "también"}
            and not any(m.tipo in {"sintoma", "bandera_roja"} for m in nuevas)
        ):
            parte = next((m for m in nuevas if m.tipo == "parte_cuerpo"), None)
            if parte and parte.asercion == EstadoAsercion.PRESENTE:
                nuevas.append(
                    MencionClinica(
                        concepto=f"MOLESTIA_{(parte.parte_cuerpo or 'GENERAL').upper()}",
                        nombre_concepto=f"Molestia en {parte.nombre_concepto.casefold()}",
                        texto_original=parte.texto_original,
                        offset=parte.offset,
                        start_char=parte.start_char,
                        end_char=parte.end_char,
                        asercion=EstadoAsercion.PRESENTE,
                        clausula_id=clausula.id,
                        sujeto=parte.sujeto,
                        confianza=0.72,
                        tipo="inferencia",
                        parte_cuerpo=parte.parte_cuerpo,
                        relacion="predicado_heredado",
                    )
                )

        # "no X sino adentro": corrige la localización, no niega el dolor.
        if clausula.conector_previo in {"sino", "sino que"} and _contiene_frase(
            clausula.texto, ("adentro", "internamente")
        ):
            interno = next(
                (m for m in nuevas if m.texto_original.casefold() in {"adentro", "internamente"}),
                None,
            )
            if interno is None:
                indice = next(
                    (
                        i
                        for i, token in enumerate(palabras)
                        if quitar_tildes(token.texto_normalizado.casefold())
                        in {"adentro", "internamente"}
                    ),
                    None,
                )
                if indice is not None:
                    token = palabras[indice]
                    parte_vinculada = ultima_anatomia_positiva or ultima_anatomia_negada
                    interno = MencionClinica(
                        concepto="DOLOR_INTERNO",
                        nombre_concepto="Dolor interno",
                        texto_original=texto[token.start_char : token.end_char],
                        offset=token.start_char,
                        start_char=token.start_char,
                        end_char=token.end_char,
                        asercion=EstadoAsercion.PRESENTE,
                        clausula_id=clausula.id,
                        sujeto="usuario",
                        confianza=0.78,
                        tipo="inferencia",
                        parte_cuerpo=parte_vinculada,
                        vinculado_a=parte_vinculada,
                        relacion="correccion_sino",
                    )
                    nuevas.append(interno)
            elif interno.asercion != EstadoAsercion.PRESENTE:
                interno = interno.model_copy(
                    update={
                        "asercion": EstadoAsercion.PRESENTE,
                        "vinculado_a": ultima_anatomia_positiva or ultima_anatomia_negada,
                        "relacion": "correccion_sino",
                    }
                )
                nuevas = [interno if m.offset == interno.offset else m for m in nuevas]

        menciones.extend(nuevas)

        contiene_negacion = _contiene_frase(
            clausula.texto,
            (
                "no",
                "ni",
                "nunca",
                "jamás",
                "jamas",
                "sin",
                "tampoco",
                "ningún",
                "ningun",
                "ninguna",
            ),
        )
        contiene_afirmacion = _contiene_frase(clausula.texto, ("sí",))
        if contiene_afirmacion:
            negacion_aditiva = False
        else:
            negacion_aditiva = contiene_negacion and any(
                m.asercion == EstadoAsercion.NEGADO for m in nuevas
            )
        if nuevas:
            estado_no_polar = next(
                (m.asercion for m in reversed(nuevas) if m.asercion != EstadoAsercion.PRESENTE),
                None,
            )
            estado_aditivo = estado_no_polar
            sujeto_aditivo = next(
                (m.sujeto for m in reversed(nuevas) if m.asercion == EstadoAsercion.OTRA_PERSONA),
                None,
            )

    motor = clausulas[0].metodo if clausulas else "reglas"
    return ResultadoAsercion(
        texto_original=texto,
        clausulas=clausulas,
        menciones=sorted(menciones, key=lambda mencion: (mencion.start_char, mencion.end_char)),
        motor_segmentacion=motor,
    )


def detectar_aserciones(
    texto: str,
    *,
    base: BaseConocimientoTriaje | None = None,
    config_dir: Path | str = DEFAULT_CONFIG_DIR,
    nlp: object | None = None,
) -> list[MencionClinica]:
    """Atajo que devuelve únicamente las menciones con su estado de aserción."""
    return analizar_aserciones(texto, base=base, config_dir=config_dir, nlp=nlp).menciones


__all__ = [
    "EstadoAsercion",
    "MencionClinica",
    "ResultadoAsercion",
    "analizar_aserciones",
    "detectar_aserciones",
]
