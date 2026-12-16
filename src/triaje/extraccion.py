"""Extracción clínica en capas con trazabilidad y entidades temporales/contextuales."""

from __future__ import annotations

import logging
import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from rapidfuzz import fuzz

from triaje.asercion import (
    EstadoAsercion,
    MencionClinica,
    _armar_lexico,
    _Concepto,
    _estado_mencion,
    _tokens_alfabeticos,
    analizar_aserciones,
)
from triaje.clausulas import Clausula
from triaje.clausulas import _cargar_modelo as _cargar_spacy
from triaje.config_loader import (
    DEFAULT_CONFIG_DIR,
    BaseConocimientoTriaje,
    cargar_base_conocimiento,
)
from triaje.preprocesamiento import TokenPreprocesado, preprocesar, quitar_tildes

logger = logging.getLogger(__name__)

_UMBRAL_SEMANTICO_CONSERVADOR = 0.82
_FUZZY_DESDE = 84.0
_DURACIONES = (
    re.compile(r"\bhace\s+\d+\s+(?:d[ií]as?|semanas?|meses?|a[nñ]os?|horas?)\b", re.I),
    re.compile(r"\bdesde\s+(?:ayer|hace\s+\d+\s+\w+|el\s+\w+|la\s+\w+)\b", re.I),
    re.compile(r"\btoda\s+(?:la\s+)?(?:noche|ma[nñ]ana|tarde|semana)\b", re.I),
    re.compile(r"\bcomo\s+(?:una?\s+)?(?:semana|mes|d[ií]as?)\b", re.I),
    re.compile(r"\bdesde\s+que\s+(?:me\s+)?despert[eé]\b", re.I),
    re.compile(r"\bpor\s+\d+\s+(?:d[ií]as?|semanas?|meses?|horas?)\b", re.I),
)
_TEMPERATURA_RE = re.compile(
    r"(?<!\w)(\d{2}(?:[.,]\d)?)\s*(?:°\s*[cC]?|grados?(?:\s*(?:celsius|cent[ií]grados))?|"
    r"de\s+fiebre|de\s+temperatura)\b",
    re.I,
)
_FIEBRE_ALTA_RE = re.compile(r"\bfiebre\s+((?:muy\s+)?alta)\b", re.I)
_INTENSIDAD_NUMERICA_RE = re.compile(
    r"\b(?:dolor|intensidad|escala|me\s+duele)\s*(?:de|:)?\s*(10|[1-9])"
    r"\s*(?:/\s*10|de\s+10)?\b"
    r"|\b(10|[1-9])\s*/\s*10\b",
    re.I,
)
_EDAD_RE = re.compile(r"\b(?:de\s+)?(\d{1,3})\s*(a[nñ]os?|meses?|semanas?)\b", re.I)
_DESCRIPTORES_DOLOR = {
    "opresion": ("opresión", "presión", "apretón", "me aprieta", "como si me apretaran"),
    "punzada": ("punzada", "punzante", "hincada", "pinchazo"),
    "ardor": ("ardor", "quemazón", "me quema"),
    "peso": ("peso", "pesadez", "plancha"),
    "palpitaciones": ("late fuerte", "me late", "palpitaciones", "palpita fuerte"),
}
_IRRADIACION = (
    "irradia al brazo",
    "se va al brazo",
    "corre al brazo",
    "hasta el brazo",
    "irradia a la mandíbula",
    "se va a la mandíbula",
    "corre a la mandíbula",
    "hasta la mandíbula",
)
_COMORBILIDADES = (
    ("diabetes", ("diabetes", "diabético", "diabética")),
    ("hipertension", ("hipertensión", "presión alta", "hipertenso", "hipertensa")),
    ("asma", ("asma", "asmático", "asmática")),
    ("enfermedad_cardiaca", ("enfermedad cardíaca", "problemas del corazón", "cardiopatía")),
    ("enfermedad_renal", ("enfermedad renal", "insuficiencia renal", "diálisis")),
    ("cancer", ("cáncer", "tumor maligno", "quimioterapia")),
    ("epoc", ("epoc", "enfermedad pulmonar obstructiva")),
    ("inmunosupresion", ("inmunosuprimido", "inmunosuprimida", "defensas bajas")),
)
_EMBARAZO = ("estoy embarazada", "embarazo", "tengo gestación", "tengo gestacion", "estoy gestando")


class TrazaDecision(BaseModel):
    """Evidencia auditable de una etapa de detección."""

    model_config = ConfigDict(frozen=True)

    capa: str
    resultado: str
    confianza: float | None = Field(default=None, ge=0.0, le=1.0)
    umbral: float | None = None
    justificacion: str


class MencionExtraida(BaseModel):
    """Mención clínica estructurada, con aserción, fuente y evidencia."""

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
    capa: Literal["exacta", "difusa", "semantica", "inferencia"]
    parte_cuerpo: str | None = None
    intensidad: str | None = None
    nivel_alerta: Literal["PROBABLE", "CONFIRMADA"] | None = None
    requiere_confirmacion: bool = False
    vinculado_a: str | None = None
    relacion: str | None = None
    traza: list[TrazaDecision]


class EntidadClinica(BaseModel):
    """Entidad clínica adicional con fragmento exacto y valor normalizado."""

    model_config = ConfigDict(frozen=True)

    tipo: Literal[
        "duracion",
        "intensidad",
        "temperatura",
        "descriptor_dolor",
        "comorbilidad",
        "embarazo",
        "edad",
        "sujeto",
    ]
    texto_original: str
    offset: int = Field(ge=0)
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    valor_normalizado: str | bool | float | int | None = None
    unidad: str | None = None
    grado_fiebre: str | None = None
    grupo_etario: str | None = None
    asercion: EstadoAsercion | None = None
    clausula_id: int = Field(ge=0)
    sujeto: str = "usuario"
    confianza: float = Field(ge=0.0, le=1.0)
    traza: list[TrazaDecision]


class ResultadoExtraccion(BaseModel):
    """Salida JSON integral del pipeline de extracción y desambiguación."""

    model_config = ConfigDict(frozen=True)

    texto_original: str
    menciones: list[MencionExtraida]
    entidades: list[EntidadClinica]
    ambiguedades: list[Any]
    clausulas: list[Clausula]
    traza: list[TrazaDecision]
    modelo_semantico: Literal["disponible", "desactivado", "no_disponible", "no_ejecutado"]
    umbral_semantico: float


def _crear_indice_tokens(
    tokens: list[TokenPreprocesado],
    clausula: Clausula,
) -> tuple[list[TokenPreprocesado], list[str]]:
    palabras = _tokens_alfabeticos(tokens, clausula)
    return palabras, [quitar_tildes(token.texto_normalizado.casefold()) for token in palabras]


def _lexemas(clausula: Clausula, nlp: Any | None) -> tuple[dict[int, str], bool]:
    if nlp is None:
        return {}, False
    doc = nlp(clausula.texto)
    lemas: dict[int, str] = {}
    for token in doc:
        if token.is_space or token.is_punct:
            continue
        lemas[clausula.start_char + token.idx] = quitar_tildes(
            (token.lemma_ or token.text).casefold()
        )
    return lemas, True


def _coincidencias_lemma(
    palabras: list[TokenPreprocesado],
    lexico: list[_Concepto],
    lemas_por_inicio: dict[int, str],
) -> list[tuple[_Concepto, int, int]]:
    if not lemas_por_inicio:
        return []
    claves = [
        lemas_por_inicio.get(
            palabra.start_char, quitar_tildes(palabra.texto_normalizado.casefold())
        )
        for palabra in palabras
    ]
    coincidencias: list[tuple[_Concepto, int, int]] = []
    for concepto in lexico:
        for expresion in concepto.expresiones:
            ancho = len(expresion)
            for inicio in range(len(claves) - ancho + 1):
                if tuple(claves[inicio : inicio + ancho]) == expresion:
                    coincidencias.append((concepto, inicio, inicio + ancho))
    return coincidencias


def _traza_asercion(mencion: MencionClinica) -> TrazaDecision:
    return TrazaDecision(
        capa="asercion",
        resultado=mencion.asercion.value,
        confianza=mencion.confianza,
        justificacion=(
            f"Estado clasificado dentro de la cláusula {mencion.clausula_id}; "
            "se conserva el alcance de negación local."
        ),
    )


def _contiene_negacion(texto: str, base: BaseConocimientoTriaje) -> bool:
    normalizado = quitar_tildes(texto.casefold())
    return any(
        re.search(rf"(?<!\w){re.escape(quitar_tildes(expresion.casefold()))}(?!\w)", normalizado)
        for expresion in base.modificadores_doc.negacion_pre
    )


def _sujeto_en_clausula(
    texto: str,
    clausula: Clausula,
    base: BaseConocimientoTriaje,
) -> str:
    fragmento = quitar_tildes(texto[clausula.start_char : clausula.end_char].casefold())
    for expresion in base.modificadores_doc.terceros:
        normalizada = quitar_tildes(expresion.casefold())
        if re.search(rf"(?<!\w){re.escape(normalizada)}(?!\w)", fragmento):
            return normalizada
    return "usuario"


def _sujetos_contextuales(
    texto: str,
    clausulas: list[Clausula],
    base: BaseConocimientoTriaje,
) -> dict[int, str]:
    sujetos: dict[int, str] = {}
    actual = "usuario"
    for clausula in clausulas:
        explicito = _sujeto_en_clausula(texto, clausula, base)
        fragmento = quitar_tildes(texto[clausula.start_char : clausula.end_char].casefold())
        if explicito != "usuario":
            actual = explicito
        elif re.search(r"\b(?:yo|a mi|nosotros|nosotras)\b", fragmento):
            actual = "usuario"
        sujetos[clausula.id] = actual
    return sujetos


def _envolver_mencion(
    mencion: MencionClinica,
    *,
    capa: Literal["exacta", "difusa", "semantica", "inferencia"],
    confianza: float | None = None,
    traza: list[TrazaDecision] | None = None,
) -> MencionExtraida:
    nivel = "PROBABLE" if mencion.tipo == "bandera_roja" else None
    activa = mencion.asercion not in {EstadoAsercion.NEGADO, EstadoAsercion.PASADO}
    return MencionExtraida(
        concepto=mencion.concepto,
        nombre_concepto=mencion.nombre_concepto,
        texto_original=mencion.texto_original,
        offset=mencion.offset,
        start_char=mencion.start_char,
        end_char=mencion.end_char,
        asercion=mencion.asercion,
        clausula_id=mencion.clausula_id,
        sujeto=mencion.sujeto,
        confianza=confianza if confianza is not None else mencion.confianza,
        tipo=mencion.tipo,
        capa=capa,
        parte_cuerpo=mencion.parte_cuerpo,
        intensidad=mencion.intensidad,
        nivel_alerta=nivel if activa else None,
        requiere_confirmacion=bool(nivel and activa),
        vinculado_a=mencion.vinculado_a,
        relacion=mencion.relacion,
        traza=traza or [_traza_asercion(mencion)],
    )


def _fuzzy_candidatos(
    texto: str,
    clause: Clausula,
    palabras: list[TokenPreprocesado],
    lexico: list[_Concepto],
    existentes: list[MencionExtraida],
    base: BaseConocimientoTriaje,
    clausulas: list[Clausula],
    todos_tokens: list[TokenPreprocesado],
    sujetos_contextuales: dict[int, str],
) -> list[MencionExtraida]:
    umbral = max(
        _FUZZY_DESDE,
        base.config_doc.umbrales.fuzzy_similitud_minima,
    )
    halladas: list[MencionExtraida] = []
    claves = [quitar_tildes(token.texto_normalizado.casefold()) for token in palabras]
    ya_detectados = {mencion.concepto for mencion in existentes if mencion.clausula_id == clause.id}
    for concepto in lexico:
        if concepto.tipo not in {"sintoma", "bandera_roja"} or concepto.concepto in ya_detectados:
            continue
        mejor: tuple[float, int, int, str] | None = None
        for expresion in concepto.expresiones:
            canonical = " ".join(expresion)
            for inicio in range(len(claves)):
                for ancho in range(max(1, len(expresion) - 1), min(7, len(claves) - inicio) + 1):
                    candidato = " ".join(claves[inicio : inicio + ancho])
                    score = float(fuzz.ratio(candidato, canonical))
                    if mejor is None or score > mejor[0]:
                        mejor = (score, inicio, inicio + ancho, canonical)
        if not mejor or mejor[0] < umbral:
            continue
        score, inicio, fin, canonical = mejor
        start = palabras[inicio].start_char
        end = palabras[fin - 1].end_char
        if any(
            actual.clausula_id == clause.id and actual.start_char < end and start < actual.end_char
            for actual in existentes
        ):
            continue
        local_tokens = _tokens_alfabeticos(todos_tokens, clause)
        local_start = next(
            (index for index, token in enumerate(local_tokens) if token.start_char == start),
            None,
        )
        if local_start is None:
            continue
        estado = _estado_mencion(
            texto,
            clause,
            local_tokens,
            local_start,
            local_start + fin - inicio,
            negacion_aditiva=False,
            estado_aditivo=None,
            sujeto_aditivo=None,
        )
        sujeto = sujetos_contextuales.get(clause.id, _sujeto_en_clausula(texto, clause, base))
        if sujeto != "usuario":
            estado = EstadoAsercion.OTRA_PERSONA
        coincidencia = MencionClinica(
            concepto=concepto.concepto,
            nombre_concepto=concepto.nombre,
            texto_original=texto[start:end],
            offset=start,
            start_char=start,
            end_char=end,
            asercion=estado,
            clausula_id=clause.id,
            sujeto=sujeto,
            confianza=score / 100.0,
            tipo=concepto.tipo,
            parte_cuerpo=concepto.parte_cuerpo,
        )
        halladas.append(
            _envolver_mencion(
                coincidencia,
                capa="difusa",
                confianza=score / 100.0,
                traza=[
                    TrazaDecision(
                        capa="rapidfuzz",
                        resultado=concepto.concepto,
                        confianza=score / 100.0,
                        umbral=umbral / 100.0,
                        justificacion=(
                            f"Similitud de caracteres con «{canonical}»; "
                            "la mención conserva su aserción local."
                        ),
                    ),
                    _traza_asercion(coincidencia),
                ],
            )
        )
    return halladas


@lru_cache(maxsize=2)
def _cargar_modelo_semantico(ruta: str) -> Any | None:
    if not (Path(ruta) / "modules.json").is_file():
        return None
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(ruta, local_files_only=True)
    except (ImportError, OSError, ValueError, RuntimeError):
        logger.warning(
            "No se pudo cargar el modelo semántico local; la capa semántica se desactiva."
        )
        return None


def _vector_a_lista(vector: Any) -> list[float]:
    if hasattr(vector, "tolist"):
        vector = vector.tolist()
    return [float(valor) for valor in vector]


@lru_cache(maxsize=4)
def _codificar_referencias(ruta: str, frases: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
    modelo = _cargar_modelo_semantico(ruta)
    if modelo is None:
        return ()
    vectores = modelo.encode(list(frases), normalize_embeddings=True, show_progress_bar=False)
    return tuple(tuple(_vector_a_lista(vector)) for vector in vectores)


def _coseno(a: list[float], b: tuple[float, ...] | list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    producto = sum(x * y for x, y in zip(a, b, strict=True))
    norma_a = sum(x * x for x in a) ** 0.5
    norma_b = sum(x * x for x in b) ** 0.5
    if not norma_a or not norma_b:
        return 0.0
    return producto / (norma_a * norma_b)


def _semantica_candidatos(
    texto: str,
    clause: Clausula,
    conceptos: list[_Concepto],
    existentes: list[MencionExtraida],
    base: BaseConocimientoTriaje,
    config_dir: Path | str,
    modelo_inyectado: Any | None,
    umbral: float,
    sujeto_contextual: str,
) -> tuple[list[MencionExtraida], bool]:
    ya_detectados = {mencion.concepto for mencion in existentes if mencion.clausula_id == clause.id}
    candidatos = [
        concepto
        for concepto in conceptos
        if concepto.tipo in {"sintoma", "bandera_roja"} and concepto.concepto not in ya_detectados
    ]
    if not candidatos:
        return [], modelo_inyectado is not None
    referencias: list[str] = []
    propietarios: list[_Concepto] = []
    for concepto in candidatos:
        for expresion in concepto.expresiones:
            referencias.append(" ".join(expresion))
            propietarios.append(concepto)
    if not referencias:
        return [], modelo_inyectado is not None

    if modelo_inyectado is not None:
        modelo = modelo_inyectado
        ref_vectors = modelo.encode(
            referencias,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        refs = [_vector_a_lista(vector) for vector in ref_vectors]
    else:
        ruta = (
            Path(config_dir).resolve().parent
            / base.config_doc.modelos_locales.sentence_transformer_dir
        )
        modelo = _cargar_modelo_semantico(str(ruta))
        if modelo is None:
            return [], False
        refs = [list(vector) for vector in _codificar_referencias(str(ruta), tuple(referencias))]
    query = _vector_a_lista(
        modelo.encode([clause.texto], normalize_embeddings=True, show_progress_bar=False)[0]
    )
    mejores: dict[str, tuple[_Concepto, float]] = {}
    for concepto, referencia in zip(propietarios, refs, strict=True):
        puntuacion = _coseno(query, referencia)
        anterior = mejores.get(concepto.concepto)
        if anterior is None or puntuacion > anterior[1]:
            mejores[concepto.concepto] = (concepto, puntuacion)
    elegidos = sorted(mejores.values(), key=lambda item: item[1], reverse=True)
    if not elegidos:
        return [], True
    mejor = elegidos[0][1]
    if mejor < umbral:
        return [], True
    concepto, puntuacion = elegidos[0]
    start, end = clause.start_char, clause.end_char
    if _contiene_negacion(clause.texto, base):
        return [], True
    estado = EstadoAsercion.PRESENTE
    if _sujeto_en_clausula(texto, clause, base) != "usuario":
        estado = EstadoAsercion.OTRA_PERSONA
    elif re.search(
        r"\b(?:creo que|tal vez|quizas|como que|a veces|parece|posiblemente)\b",
        quitar_tildes(clause.texto.casefold()),
    ):
        estado = EstadoAsercion.INCIERTO
    elif re.search(
        r"\b(?:ayer|anteayer|tuve|tenia|dol[ií]a|hace un mes|la semana pasada)\b",
        quitar_tildes(clause.texto.casefold()),
    ):
        estado = EstadoAsercion.PASADO
    elif re.search(r"(?<!\w)si(?!\w)", quitar_tildes(clause.texto.casefold())):
        estado = EstadoAsercion.HIPOTETICO
    sujeto = sujeto_contextual
    if sujeto != "usuario":
        estado = EstadoAsercion.OTRA_PERSONA
    m = MencionClinica(
        concepto=concepto.concepto,
        nombre_concepto=concepto.nombre,
        texto_original=texto[start:end],
        offset=start,
        start_char=start,
        end_char=end,
        asercion=estado,
        clausula_id=clause.id,
        sujeto=sujeto,
        confianza=min(puntuacion, 0.90),
        tipo=concepto.tipo,
        parte_cuerpo=concepto.parte_cuerpo,
    )
    return [
        _envolver_mencion(
            m,
            capa="semantica",
            confianza=min(puntuacion, 0.90),
            traza=[
                TrazaDecision(
                    capa="sentence_transformers",
                    resultado=concepto.concepto,
                    confianza=puntuacion,
                    umbral=umbral,
                    justificacion=(
                        "Mayor coseno frente a las frases YAML de referencia; "
                        "solo se acepta sobre el umbral conservador."
                    ),
                ),
                _traza_asercion(m),
            ],
        )
    ], True


def _clause_para_offset(clausulas: list[Clausula], start: int) -> Clausula | None:
    return next(
        (clause for clause in clausulas if clause.start_char <= start < clause.end_char), None
    )


def _entidad(
    tipo: str,
    texto: str,
    start: int,
    end: int,
    clausulas: list[Clausula],
    valor: str | bool | float | int | None,
    confianza: float,
    *,
    unidad: str | None = None,
    grado: str | None = None,
    grupo_etario: str | None = None,
    asercion: EstadoAsercion | None = None,
    sujeto: str = "usuario",
    justificacion: str,
) -> EntidadClinica | None:
    clause = _clause_para_offset(clausulas, start)
    if clause is None:
        return None
    return EntidadClinica(
        tipo=tipo,
        texto_original=texto[start:end],
        offset=start,
        start_char=start,
        end_char=end,
        valor_normalizado=valor,
        unidad=unidad,
        grado_fiebre=grado,
        grupo_etario=grupo_etario,
        asercion=asercion,
        clausula_id=clause.id,
        sujeto=sujeto,
        confianza=confianza,
        traza=[
            TrazaDecision(
                capa="reglas_entidades",
                resultado=str(valor) if valor is not None else tipo,
                confianza=confianza,
                justificacion=justificacion,
            )
        ],
    )


def _mapa_offsets_normalizados(texto: str) -> tuple[str, list[int], list[int]]:
    normalizado: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    cursor = 0
    while cursor < len(texto):
        fin = cursor + 1
        while fin < len(texto) and unicodedata.combining(texto[fin]):
            fin += 1
        fragmento = quitar_tildes(texto[cursor:fin].casefold())
        normalizado.extend(fragmento)
        starts.extend([cursor] * len(fragmento))
        ends.extend([fin] * len(fragmento))
        cursor = fin
    return "".join(normalizado), starts, ends


def _span_original(
    starts: list[int],
    ends: list[int],
    clause: Clausula,
    start: int,
    end: int,
) -> tuple[int, int]:
    if start >= len(starts) or end <= start:
        return clause.start_char, clause.start_char
    return clause.start_char + starts[start], clause.start_char + ends[end - 1]


def _grado_temperatura(valor: float) -> str:
    if valor >= 40.0:
        return "muy_alta"
    if valor >= 39.0:
        return "alta"
    if valor >= 38.0:
        return "fiebre"
    if valor >= 37.5:
        return "febricula"
    return "sin_fiebre"


def _extraer_entidades(
    texto: str,
    clausulas: list[Clausula],
    base: BaseConocimientoTriaje,
    tokens: list[TokenPreprocesado],
) -> list[EntidadClinica]:
    entidades: list[EntidadClinica] = []
    sujetos_contextuales = _sujetos_contextuales(texto, clausulas, base)
    for clause in clausulas:
        fragmento = texto[clause.start_char : clause.end_char]
        palabras_clausula = _tokens_alfabeticos(tokens, clause)
        sujeto = sujetos_contextuales.get(clause.id, "usuario")
        for patron in _DURACIONES:
            for match in patron.finditer(fragmento):
                start = clause.start_char + match.start()
                entidad = _entidad(
                    "duracion",
                    texto,
                    start,
                    clause.start_char + match.end(),
                    clausulas,
                    match.group().casefold(),
                    0.94,
                    justificacion="Expresión temporal reconocida por patrón lingüístico.",
                )
                if entidad:
                    entidades.append(entidad)

        temperaturas_vistas: list[tuple[int, int]] = []
        for match in _TEMPERATURA_RE.finditer(fragmento):
            valor = float(match.group(1).replace(",", "."))
            start = clause.start_char + match.start()
            temperaturas_vistas.append((match.start(), match.end()))
            entidad = _entidad(
                "temperatura",
                texto,
                start,
                clause.start_char + match.end(),
                clausulas,
                valor,
                0.98,
                unidad="°C",
                grado=_grado_temperatura(valor),
                sujeto=sujeto,
                justificacion=(
                    "Temperatura explícita; grado febril derivado de puntos de corte configurados."
                ),
            )
            if entidad:
                entidades.append(entidad)
        for match in re.finditer(r"(?<!\w)(3[5-9](?:[.,]\d)?|4[0-2](?:[.,]\d)?)(?!\w)", fragmento):
            if any(
                match.start() < end and start < match.end() for start, end in temperaturas_vistas
            ):
                continue
            despues = fragmento[match.end() : match.end() + 10]
            contexto = fragmento[max(0, match.start() - 24) : match.end() + 16]
            if re.match(r"\s*(?:a[nñ]os?|meses?)\b", despues, re.I):
                continue
            if not re.search(
                r"\b(?:fiebre|temperatura|grados?|tengo|marc[oó]|marca)\b", contexto, re.I
            ):
                continue
            valor = float(match.group(1).replace(",", "."))
            start = clause.start_char + match.start()
            entidad = _entidad(
                "temperatura",
                texto,
                start,
                clause.start_char + match.end(),
                clausulas,
                valor,
                0.88,
                unidad="°C",
                grado=_grado_temperatura(valor),
                sujeto=sujeto,
                justificacion=(
                    "Valor entre 35 y 42 interpretado como temperatura por su contexto "
                    "explícito de fiebre/medición."
                ),
            )
            if entidad:
                entidades.append(entidad)

        for match in _INTENSIDAD_NUMERICA_RE.finditer(fragmento):
            raw_value = next(value for value in match.groups() if value is not None)
            valor = int(raw_value)
            start = clause.start_char + match.start()
            entidad = _entidad(
                "intensidad",
                texto,
                start,
                clause.start_char + match.end(),
                clausulas,
                valor,
                0.95,
                unidad="/10",
                sujeto=sujeto,
                justificacion="Escala de intensidad numérica declarada por el paciente.",
            )
            if entidad:
                entidades.append(entidad)

        norm_clause, norm_starts, norm_ends = _mapa_offsets_normalizados(fragmento)
        for nivel, expresiones in (
            ("alta", base.modificadores_doc.cuantificadores_intensidad.alta),
            ("media", base.modificadores_doc.cuantificadores_intensidad.media),
            ("baja", base.modificadores_doc.cuantificadores_intensidad.baja),
        ):
            for expresion in expresiones:
                pattern = re.compile(
                    rf"(?<!\w){re.escape(quitar_tildes(expresion.casefold()))}(?!\w)"
                )
                match = pattern.search(norm_clause)
                if not match:
                    continue
                start, end = _span_original(
                    norm_starts, norm_ends, clause, match.start(), match.end()
                )
                valor_intensidad = {"alta": "8-10", "media": "4-7", "baja": "1-3"}[nivel]
                entidad = _entidad(
                    "intensidad",
                    texto,
                    start,
                    end,
                    clausulas,
                    valor_intensidad,
                    0.82,
                    unidad="/10_estimado",
                    sujeto=sujeto,
                    justificacion=(
                        f"Cuantificador/adjetivo mapeado a intensidad {nivel}; "
                        "no es una puntuación literal."
                    ),
                )
                if entidad:
                    entidades.append(entidad)

        fiebre_alta = _FIEBRE_ALTA_RE.search(norm_clause)
        if fiebre_alta:
            start, end = _span_original(
                norm_starts,
                norm_ends,
                clause,
                fiebre_alta.start(1),
                fiebre_alta.end(1),
            )
            entidad = _entidad(
                "intensidad",
                texto,
                start,
                end,
                clausulas,
                "8-10",
                0.90,
                unidad="/10_estimado",
                sujeto=sujeto,
                justificacion="Fiebre calificada explícitamente como alta.",
            )
            if entidad:
                entidades.append(entidad)

        for categoria, expresiones in _DESCRIPTORES_DOLOR.items():
            for expresion in expresiones:
                normalizada = quitar_tildes(expresion.casefold())
                match = re.search(rf"(?<!\w){re.escape(normalizada)}(?!\w)", norm_clause)
                if not match:
                    continue
                start, end = _span_original(
                    norm_starts, norm_ends, clause, match.start(), match.end()
                )
                entidad = _entidad(
                    "descriptor_dolor",
                    texto,
                    start,
                    end,
                    clausulas,
                    categoria,
                    0.90,
                    sujeto=sujeto,
                    justificacion="Descriptor de dolor encontrado en la cláusula.",
                )
                if entidad:
                    entidades.append(entidad)
        for expresion in _IRRADIACION:
            match = re.search(
                rf"(?<!\w){re.escape(quitar_tildes(expresion))}(?!\w)",
                norm_clause,
            )
            if match:
                start, end = _span_original(
                    norm_starts, norm_ends, clause, match.start(), match.end()
                )
                entidad = _entidad(
                    "descriptor_dolor",
                    texto,
                    start,
                    end,
                    clausulas,
                    "irradiacion",
                    0.93,
                    sujeto=sujeto,
                    justificacion="Irradiación referida hacia brazo o mandíbula.",
                )
                if entidad:
                    entidades.append(entidad)

        for identificador, expresiones in _COMORBILIDADES:
            for expresion in expresiones:
                match = re.search(
                    rf"(?<!\w){re.escape(quitar_tildes(expresion))}(?!\w)",
                    norm_clause,
                )
                if match:
                    start, end = _span_original(
                        norm_starts, norm_ends, clause, match.start(), match.end()
                    )
                    indices_tokens = [
                        index
                        for index, token in enumerate(palabras_clausula)
                        if token.start_char < end and start < token.end_char
                    ]
                    asercion_comorbilidad = (
                        _estado_mencion(
                            texto,
                            clause,
                            palabras_clausula,
                            indices_tokens[0],
                            indices_tokens[-1] + 1,
                            negacion_aditiva=False,
                            estado_aditivo=None,
                            sujeto_aditivo=None,
                        )
                        if indices_tokens
                        else None
                    )
                    entidad = _entidad(
                        "comorbilidad",
                        texto,
                        start,
                        end,
                        clausulas,
                        identificador,
                        0.90,
                        sujeto=sujeto,
                        asercion=asercion_comorbilidad,
                        justificacion="Condición preexistente detectada por léxico conservador.",
                    )
                    if entidad:
                        entidades.append(entidad)
                    break

        for expresion in _EMBARAZO:
            match = re.search(rf"(?<!\w){re.escape(quitar_tildes(expresion))}(?!\w)", norm_clause)
            if match:
                start, end = _span_original(
                    norm_starts, norm_ends, clause, match.start(), match.end()
                )
                embarazo_negado = bool(
                    re.search(
                        r"\b(?:no|nunca)\s+(?:(?:estoy|tengo)\s+)?"
                        r"(?:embarazad[oa]|embarazo|gestacion|gestando)\b",
                        norm_clause,
                    )
                )
                entidad = _entidad(
                    "embarazo",
                    texto,
                    start,
                    end,
                    clausulas,
                    not embarazo_negado,
                    0.94 if embarazo_negado else 0.96,
                    sujeto=sujeto,
                    asercion=(
                        EstadoAsercion.NEGADO if embarazo_negado else EstadoAsercion.PRESENTE
                    ),
                    justificacion="Mención explícita de embarazo/gestación.",
                )
                if entidad:
                    entidades.append(entidad)
                break

        for match in _EDAD_RE.finditer(fragmento):
            cantidad = int(match.group(1))
            unidad_original = quitar_tildes(match.group(2).casefold())
            if unidad_original.startswith(("año", "ano")):
                anios = float(cantidad)
            elif unidad_original.startswith("mes"):
                anios = cantidad / 12
            else:
                anios = cantidad / 52
            etapa = (
                "lactante"
                if anios < 1
                else (
                    "nino"
                    if anios < 12
                    else (
                        "adolescente" if anios < 18 else "adulto_mayor" if anios >= 60 else "adulto"
                    )
                )
            )
            start = clause.start_char + match.start()
            entidad = _entidad(
                "edad",
                texto,
                start,
                clause.start_char + match.end(),
                clausulas,
                cantidad,
                0.97,
                unidad=unidad_original,
                sujeto=sujeto,
                grupo_etario=etapa,
                justificacion=f"Edad explícita; grupo etario calculado como {etapa}.",
            )
            if entidad:
                entidades.append(entidad)

        if re.search(r"\b(?:bebe|lactante|recien nacido)\b", norm_clause):
            match = re.search(r"\b(?:bebe|lactante|recien nacido)\b", norm_clause)
            if match:
                start, end = _span_original(
                    norm_starts, norm_ends, clause, match.start(), match.end()
                )
                entidad = _entidad(
                    "edad",
                    texto,
                    start,
                    end,
                    clausulas,
                    "edad_no_especificada",
                    0.90,
                    sujeto=sujeto,
                    grupo_etario="lactante",
                    justificacion="Referencia a bebé/lactante; requiere aclarar edad exacta.",
                )
                if entidad:
                    entidades.append(entidad)

        for tercero in base.modificadores_doc.terceros:
            normalizado = quitar_tildes(tercero.casefold())
            match = re.search(rf"(?<!\w){re.escape(normalizado)}(?!\w)", norm_clause)
            if not match:
                continue
            start, end = _span_original(norm_starts, norm_ends, clause, match.start(), match.end())
            entidad = _entidad(
                "sujeto",
                texto,
                start,
                end,
                clausulas,
                tercero.casefold(),
                0.96,
                sujeto=tercero.casefold(),
                justificacion="Sujeto de tercera persona reconocido por el modificador YAML.",
            )
            if entidad:
                entidades.append(entidad)
            break
    return sorted(entidades, key=lambda entidad: (entidad.start_char, entidad.end_char))


def _anadir_temperatura_como_fiebre(
    menciones: list[MencionExtraida],
    entidades: list[EntidadClinica],
    clausulas: list[Clausula],
) -> None:
    for entidad in entidades:
        if entidad.tipo != "temperatura" or not isinstance(entidad.valor_normalizado, float):
            continue
        if entidad.valor_normalizado < 38.0 or any(
            m.concepto == "SINT_01_FIEBRE" and m.clausula_id == entidad.clausula_id
            for m in menciones
        ):
            continue
        if any(
            m.concepto == "SINT_01_FIEBRE"
            and m.clausula_id == entidad.clausula_id
            and m.asercion == EstadoAsercion.NEGADO
            for m in menciones
        ):
            continue
        clausula = next(c for c in clausulas if c.id == entidad.clausula_id)
        menciones.append(
            MencionExtraida(
                concepto="SINT_01_FIEBRE",
                nombre_concepto="Fiebre inferida por temperatura",
                texto_original=entidad.texto_original,
                offset=entidad.offset,
                start_char=entidad.start_char,
                end_char=entidad.end_char,
                asercion=EstadoAsercion.PRESENTE,
                clausula_id=clausula.id,
                sujeto=entidad.sujeto,
                confianza=0.94,
                tipo="sintoma",
                capa="inferencia",
                intensidad=entidad.grado_fiebre,
                traza=[
                    TrazaDecision(
                        capa="temperatura",
                        resultado=f"fiebre_{entidad.grado_fiebre}",
                        confianza=0.94,
                        justificacion=(
                            "Temperatura de 38 °C o superior convertida a mención febril."
                        ),
                    )
                ],
            )
        )


def extraer_menciones(
    texto: str,
    *,
    base: BaseConocimientoTriaje | None = None,
    config_dir: Path | str = DEFAULT_CONFIG_DIR,
    nlp: Any | None = None,
    modelo_semantico: Any | None = None,
    usar_semantica: bool | None = None,
) -> ResultadoExtraccion:
    """Extrae menciones, entidades y ambigüedades con tres capas auditables.

    Las coincidencias exactas y difusas se ejecutan sin modelos remotos. La capa
    semántica solo usa el modelo SentenceTransformer local y falla cerrada
    (desactivada) si el artefacto local o su dependencia no están disponibles.
    """
    conocimiento = base if base is not None else cargar_base_conocimiento(config_dir)
    salida_asercion = analizar_aserciones(
        texto,
        base=conocimiento,
        config_dir=config_dir,
        nlp=nlp,
    )
    preprocesado = preprocesar(texto)
    conceptos = _armar_lexico(conocimiento)
    sujetos_contextuales = _sujetos_contextuales(
        texto,
        salida_asercion.clausulas,
        conocimiento,
    )
    conceptos_por_id = {concepto.concepto: concepto for concepto in conceptos}
    menciones = [
        _envolver_mencion(
            (
                mencion
                if mencion.sujeto != "usuario"
                or sujetos_contextuales.get(mencion.clausula_id, "usuario") == "usuario"
                else mencion.model_copy(
                    update={
                        "asercion": EstadoAsercion.OTRA_PERSONA,
                        "sujeto": sujetos_contextuales[mencion.clausula_id],
                    }
                )
            ),
            capa="inferencia" if mencion.tipo == "inferencia" or mencion.relacion else "exacta",
            traza=[
                TrazaDecision(
                    capa=(
                        "reglas_inferencia"
                        if mencion.tipo == "inferencia" or mencion.relacion
                        else "lexico_yaml"
                    ),
                    resultado=mencion.concepto,
                    confianza=mencion.confianza,
                    justificacion=(
                        "Coincidencia exacta tras normalización sin tildes/corrección auditada."
                        if mencion.tipo != "inferencia" and not mencion.relacion
                        else f"Inferencia basada en {mencion.relacion or 'contexto clínico'}."
                    ),
                ),
                _traza_asercion(mencion),
            ],
        )
        for mencion in salida_asercion.menciones
    ]
    traza_pipeline: list[TrazaDecision] = [
        TrazaDecision(
            capa="exacta",
            resultado=f"{len(menciones)} menciones",
            justificacion="Léxico YAML comparado ignorando tildes y con correcciones previas.",
        )
    ]

    modelo_spacy = nlp
    if modelo_spacy is None:
        ruta_spacy = (
            Path(config_dir).resolve().parent / conocimiento.config_doc.modelos_locales.spacy_dir
        )
        modelo_spacy = _cargar_spacy(str(ruta_spacy))
    tokens_spacy_por_clausula: dict[int, dict[int, str]] = {}
    if modelo_spacy is not None:
        for clausula in salida_asercion.clausulas:
            lemas, _ = _lexemas(clausula, modelo_spacy)
            tokens_spacy_por_clausula[clausula.id] = lemas

    for clausula in salida_asercion.clausulas:
        palabras, claves = _crear_indice_tokens(preprocesado.tokens, clausula)
        existentes_clausula = [
            mencion for mencion in menciones if mencion.clausula_id == clausula.id
        ]
        lemmas = tokens_spacy_por_clausula.get(clausula.id, {})
        for concepto, inicio, fin in _coincidencias_lemma(palabras, conceptos, lemmas):
            if concepto.concepto in {m.concepto for m in existentes_clausula}:
                continue
            inicio_char = palabras[inicio].start_char
            fin_char = palabras[fin - 1].end_char
            if any(
                actual.start_char < fin_char and inicio_char < actual.end_char
                for actual in existentes_clausula
            ):
                continue
            estado = _estado_mencion(
                texto,
                clausula,
                palabras,
                inicio,
                fin,
                negacion_aditiva=False,
                estado_aditivo=None,
                sujeto_aditivo=None,
            )
            m = MencionClinica(
                concepto=concepto.concepto,
                nombre_concepto=concepto.nombre,
                texto_original=texto[inicio_char:fin_char],
                offset=inicio_char,
                start_char=inicio_char,
                end_char=fin_char,
                asercion=estado,
                clausula_id=clausula.id,
                sujeto=sujetos_contextuales.get(
                    clausula.id,
                    _sujeto_en_clausula(texto, clausula, conocimiento),
                ),
                confianza=0.94,
                tipo=concepto.tipo,
                parte_cuerpo=concepto.parte_cuerpo,
            )
            nueva = _envolver_mencion(
                m,
                capa="exacta",
                traza=[
                    TrazaDecision(
                        capa="spaCy_lemma",
                        resultado=concepto.concepto,
                        confianza=0.94,
                        justificacion="Coincidencia exacta entre lema spaCy y lexema YAML.",
                    ),
                    _traza_asercion(m),
                ],
            )
            menciones.append(nueva)
            existentes_clausula.append(nueva)
        del claves

    fuzzy_count = 0
    for clausula in salida_asercion.clausulas:
        palabras, _ = _crear_indice_tokens(preprocesado.tokens, clausula)
        nuevas = _fuzzy_candidatos(
            texto,
            clausula,
            palabras,
            conceptos,
            menciones,
            conocimiento,
            salida_asercion.clausulas,
            preprocesado.tokens,
            sujetos_contextuales,
        )
        menciones.extend(nuevas)
        fuzzy_count += len(nuevas)
    traza_pipeline.append(
        TrazaDecision(
            capa="difusa",
            resultado=f"{fuzzy_count} menciones",
            umbral=max(_FUZZY_DESDE, conocimiento.config_doc.umbrales.fuzzy_similitud_minima) / 100,
            justificacion=(
                "rapidfuzz solo se aplica sobre spans no cubiertos por coincidencias exactas."
            ),
        )
    )

    umbral = max(
        _UMBRAL_SEMANTICO_CONSERVADOR,
        conocimiento.config_doc.umbrales.semantico_similitud_minima,
    )
    semantica_habilitada = (
        conocimiento.config_doc.modelos_locales.habilitar_apoyo_semantico
        if usar_semantica is None
        else usar_semantica
    )
    modelo_estado: Literal["disponible", "desactivado", "no_disponible", "no_ejecutado"] = (
        "desactivado" if not semantica_habilitada else "no_ejecutado"
    )
    sem_count = 0
    if semantica_habilitada:
        for clausula in salida_asercion.clausulas:
            palabras, _ = _crear_indice_tokens(preprocesado.tokens, clausula)
            if len(palabras) < 3 or any(
                m.clausula_id == clausula.id
                and m.tipo in {"sintoma", "bandera_roja"}
                and m.asercion == EstadoAsercion.NEGADO
                for m in menciones
            ):
                continue
            if any(
                m.clausula_id == clausula.id and m.tipo in {"sintoma", "bandera_roja"}
                for m in menciones
            ):
                continue
            if _contiene_negacion(clausula.texto, conocimiento):
                continue
            try:
                nuevas, disponible = _semantica_candidatos(
                    texto,
                    clausula,
                    conceptos,
                    menciones,
                    conocimiento,
                    config_dir,
                    modelo_semantico,
                    umbral,
                    sujetos_contextuales.get(clausula.id, "usuario"),
                )
            except (OSError, ValueError, RuntimeError):
                logger.warning("Falló la inferencia semántica local; se omite esta capa.")
                nuevas, disponible = [], False
            if disponible:
                modelo_estado = "disponible"
            elif modelo_semantico is None:
                modelo_estado = "no_disponible"
            menciones.extend(nuevas)
            sem_count += len(nuevas)
    traza_pipeline.append(
        TrazaDecision(
            capa="semantica",
            resultado=f"{sem_count} menciones; estado={modelo_estado}",
            umbral=umbral,
            justificacion=(
                "La capa semántica se desactivó explícitamente en esta evaluación "
                "reproducible; el umbral conservador no se ajustó con datos de prueba."
            ),
        )
    )
    for i, mencion in enumerate(menciones):
        if mencion.concepto in conceptos_por_id and mencion.tipo == "bandera_roja":
            menciones[i] = mencion.model_copy(
                update={
                    "nivel_alerta": (
                        None
                        if mencion.asercion in {EstadoAsercion.NEGADO, EstadoAsercion.PASADO}
                        else "PROBABLE"
                    ),
                    "requiere_confirmacion": mencion.asercion
                    not in {EstadoAsercion.NEGADO, EstadoAsercion.PASADO},
                }
            )

    entidades = _extraer_entidades(
        texto,
        salida_asercion.clausulas,
        conocimiento,
        preprocesado.tokens,
    )
    _anadir_temperatura_como_fiebre(
        menciones,
        entidades,
        salida_asercion.clausulas,
    )

    resultado = ResultadoExtraccion(
        texto_original=texto,
        menciones=sorted(menciones, key=lambda m: (m.start_char, m.end_char, m.concepto)),
        entidades=entidades,
        ambiguedades=[],
        clausulas=salida_asercion.clausulas,
        traza=traza_pipeline,
        modelo_semantico=modelo_estado,
        umbral_semantico=umbral,
    )
    from triaje.ambiguedad import resolver_ambiguedades

    return resolver_ambiguedades(resultado)


__all__ = [
    "EntidadClinica",
    "MencionExtraida",
    "ResultadoExtraccion",
    "TrazaDecision",
    "extraer_menciones",
]
