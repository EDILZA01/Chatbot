"""Módulo de preprocesamiento robusto y normalización clínica con trazabilidad.

Convierte texto espontáneo y ruidoso en español (incluyendo español peruano/andino,
mensajes sin puntuación dictados por voz, abreviaturas de chat, alargamientos
expresivos, emojis y errores ortográficos) en texto normalizado conservando los
offsets exactos (`start_char`, `end_char`) sobre el texto original y protegiendo
el vocabulario general del español contra sobrecorrecciones.
"""

from __future__ import annotations

import logging
import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from rapidfuzz.distance import DamerauLevenshtein

from triaje.config_loader import (
    DEFAULT_CONFIG_DIR,
    BaseConocimientoTriaje,
    cargar_base_conocimiento,
)

logger = logging.getLogger(__name__)

_PUNTUACION_CHARS = set(".,;:?!¿¡()/-'\"")
_SIN_ESPACIO_ANTES = {",", ".", ";", ":", "?", "!", ")"}
_SIN_ESPACIO_DESPUES = {"¿", "¡", "("}

# Mapa explícito de vocales con tilde o diéresis -> sin tilde (preservando ñ/Ñ)
_MAPA_SIN_TILDES = str.maketrans(
    {
        "á": "a",
        "é": "e",
        "í": "i",
        "ó": "o",
        "ú": "u",
        "ü": "u",
        "Á": "A",
        "É": "E",
        "Í": "I",
        "Ó": "O",
        "Ú": "U",
        "Ü": "U",
        "à": "a",
        "è": "e",
        "ì": "i",
        "ò": "o",
        "ù": "u",
        "â": "a",
        "ê": "e",
        "î": "i",
        "ô": "o",
        "û": "u",
    }
)

_VOCALES = set("aeiouáéíóúü")
_CONSONANTES_NO_DUPLICABLES_RE = re.compile(r"([bdfghjkmpqstvwxyzñ])\1+")
_VOCALES_DOBLES_NO_EE_RE = re.compile(r"([aiouáéíóúü])\1+")
_TRES_O_MAS_RE = re.compile(r"(.)\1{2,}")


TipoToken = Literal["palabra", "puntuacion", "emoji_traducido", "numero"]


class TokenPreprocesado(BaseModel):
    """Token normalizado con trazabilidad exacta al span del texto original."""

    model_config = ConfigDict(frozen=True)

    indice: int = Field(ge=0)
    texto_original: str
    texto_normalizado: str
    forma_sin_tildes: str
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    tipo: TipoToken
    fue_corregido: bool


class RegistroCorreccion(BaseModel):
    """Evento auditable de normalización o corrección sobre un span original."""

    model_config = ConfigDict(frozen=True)

    original: str
    correccion: str
    motivo: str
    confianza: float = Field(ge=0.0, le=1.0)
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)


class ResultadoPreprocesamiento(BaseModel):
    """Objeto de salida de `preprocesar(texto)` con trazabilidad completa."""

    model_config = ConfigDict(frozen=True)

    texto_original: str
    texto_normalizado: str
    texto_sin_tildes: str
    tokens: list[TokenPreprocesado]
    correcciones: list[RegistroCorreccion]


def quitar_tildes(texto: str) -> str:
    """Elimina tildes y diéresis conservando intacta la letra `ñ`/`Ñ`."""
    nfc = unicodedata.normalize("NFC", texto)
    protegido = nfc.replace("ñ", "\x01").replace("Ñ", "\x02")
    traducido = protegido.translate(_MAPA_SIN_TILDES)
    # Limpieza adicional por si quedaran marcas combinantes raras
    nfd = unicodedata.normalize("NFD", traducido)
    limpio = "".join(ch for ch in nfd if unicodedata.combining(ch) == 0)
    return limpio.replace("\x01", "ñ").replace("\x02", "Ñ")


def equivalen_sin_tildes(texto_a: str, texto_b: str) -> bool:
    """Compara dos cadenas ignorando mayúsculas y tildes, pero respetando la `ñ`."""
    return quitar_tildes(texto_a).casefold().strip() == quitar_tildes(texto_b).casefold().strip()


def clave_fonetica_es(palabra: str) -> str:
    """Genera una representación fonética aproximada del español latinoamericano/peruano.

    Captura seseo (`c/s/z`), betacismo (`b/v`), yeísmo (`ll/y`), velares (`c/k/qu`),
    `h` muda o aspirada inicial (`ahogo`/`ajogo`/`aogo`), nasal ante bilabial (`np->mp`)
    y neutralización líquida final (`dolol->dolor`).
    """
    s = quitar_tildes(palabra.casefold().strip())
    if not s:
        return ""

    # Equivalencias de dígrafos primero
    s = s.replace("qu", "k")
    s = s.replace("ch", "x")
    s = s.replace("ll", "y")
    s = s.replace("rr", "r")
    s = re.sub(r"gu([ei])", r"g\1", s)
    s = re.sub(r"c([ei])", r"s\1", s)
    s = re.sub(r"g([ei])", r"j\1", s)
    s = re.sub(r"c([aou])", r"k\1", s)
    s = re.sub(r"c([^aeiouh])", r"k\1", s)
    if s.endswith("c"):
        s = s[:-1] + "k"

    # Alternancia aspirada/muda típica: ajogo / ahogo / aogo
    s = re.sub(r"^a[hj]o", "ao", s)
    s = s.replace("h", "")

    # Unificación de consonantes homófonas en español peruano/latinoamericano
    s = s.replace("v", "b")
    s = s.replace("z", "s")
    s = s.replace("np", "mp").replace("nb", "mb")

    # Colapso de letras idénticas adyacentes en clave fonética
    s = re.sub(r"(.)\1+", r"\1", s)

    # Neutralización frecuente r/l en coda final en errores (dolol -> dolor)
    if len(s) >= 5 and s.endswith("l") and s.startswith("dolo"):
        s = s[:-1] + "r"

    return s


def _grupo_inicial_es(palabra_sin_tilde: str) -> set[str]:
    """Devuelve el conjunto de grafemas/sonidos iniciales compatibles en español."""
    w = palabra_sin_tilde.casefold()
    if not w:
        return set()

    if w.startswith("ch"):
        return {"ch"}
    if w.startswith(("ll", "y")):
        return {"ll", "y"}

    c0 = w[0]
    c1 = w[1] if len(w) > 1 else ""

    if c0 == "h" and c1 in "aeiou":
        grupos = {c1, "h"}
        if c1 in "aou":
            grupos.add("j")
        return grupos

    if c0 in "aeiou":
        grupos = {c0, "h"}
        if w.startswith(("ajo", "aho", "ao")):
            grupos.update({"a", "h", "j"})
        return grupos

    if c0 in {"b", "v"}:
        return {"b", "v"}

    if c0 == "c":
        if c1 in {"e", "i"}:
            return {"c", "s", "z"}
        return {"c", "k", "q"}

    if c0 in {"k", "q"}:
        return {"c", "k", "q"}

    if c0 in {"s", "z"}:
        return {"c", "s", "z"}

    if c0 == "g" and c1 in {"e", "i"}:
        return {"g", "j"}

    if c0 == "j":
        return {"g", "j", "h"}

    return {c0}


def _normalizar_nfc_con_alineacion(texto: str) -> tuple[str, list[int], list[int]]:
    """Convierte a Unicode NFC manteniendo mapeo exacto a índices del string original."""
    if not texto:
        return "", [], []

    partes_nfc: list[str] = []
    orig_starts: list[int] = []
    orig_ends: list[int] = []

    n = len(texto)
    i = 0
    while i < n:
        j = i + 1
        while j < n and unicodedata.combining(texto[j]) > 0:
            j += 1
        cluster_orig = texto[i:j]
        cluster_nfc = unicodedata.normalize("NFC", cluster_orig)
        for ch in cluster_nfc:
            partes_nfc.append(ch)
            orig_starts.append(i)
            orig_ends.append(j)
        i = j

    return "".join(partes_nfc), orig_starts, orig_ends


def _es_letra_palabra(ch: str) -> bool:
    """Determina si un codepoint pertenece a una palabra alfabética."""
    return unicodedata.category(ch).startswith("L")


def _es_codepoint_emoji_o_modificador(ch: str) -> bool:
    """Detecta emojis, selectores de variación y uniones ZWJ."""
    cp = ord(ch)
    if cp in (0x200D, 0xFE0E, 0xFE0F, 0x20E3):
        return True
    if 0x1F000 <= cp <= 0x1FAFF:
        return True
    if 0x2600 <= cp <= 0x27BF:
        return True
    if 0xFE00 <= cp <= 0xFE0F:
        return True
    return unicodedata.category(ch) in {"So", "Sk"}


@lru_cache(maxsize=1)
def _cargar_vocabulario_general_spacy(spacy_dir_str: str) -> frozenset[str]:
    """Carga de forma perezosa y offline formas léxicas válidas desde `es_core_news_md`.

    Solo incluye palabras alfabéticas en minúsculas que poseen vector denso real
    en el modelo local de spaCy, sirviendo como respaldo adicional para no alterar
    vocabulario cotidiano del español.
    """
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    ruta = Path(spacy_dir_str)
    if not (ruta / "meta.json").exists():
        return frozenset()

    try:
        import spacy

        nlp = spacy.load(ruta, exclude=["parser", "ner", "lemmatizer", "attribute_ruler"])
        palabras: set[str] = set()
        # Extraer claves con vector registrado en el vocabulario de vectores
        for key_hash in nlp.vocab.vectors:
            if key_hash in nlp.vocab.strings:
                forma = nlp.vocab.strings[key_hash]
                if (
                    len(forma) >= 3
                    and forma.isalpha()
                    and forma.islower()
                    and not _TRES_O_MAS_RE.search(forma)
                ):
                    palabras.add(unicodedata.normalize("NFC", forma))
        return frozenset(palabras)
    except Exception:
        return frozenset()


class PreprocesadorClinico:
    """Pipeline determinista y auditable de normalización de texto clínico ruidoso."""

    def __init__(
        self,
        base: BaseConocimientoTriaje | None = None,
        config_dir: Path | str = DEFAULT_CONFIG_DIR,
    ) -> None:
        self._base = base if base is not None else cargar_base_conocimiento(config_dir)
        cfg_prep = self._base.preprocesamiento_doc
        self._params_fuzzy = cfg_prep.parametros_fuzzy

        # 1. Mapa de emojis reconocibles (incluyendo variante sin U+FE0F)
        self._emojis_map: dict[str, str] = {}
        for emo, trad in cfg_prep.emojis_clinicos.items():
            emo_nfc = unicodedata.normalize("NFC", emo)
            self._emojis_map[emo_nfc] = trad.strip().lower()
            sin_vs = emo_nfc.replace("\ufe0f", "")
            if sin_vs and sin_vs not in self._emojis_map:
                self._emojis_map[sin_vs] = trad.strip().lower()
        self._emojis_ordenados = sorted(self._emojis_map.keys(), key=len, reverse=True)

        # 2. Abreviaturas de mensajería
        self._abreviaturas: dict[str, str] = {
            k.strip().casefold(): v.strip().lower() for k, v in cfg_prep.abreviaturas.items()
        }

        # 3. Errores frecuentes auditados + unigramas de variantes_errores/errores_comunes
        self._errores_directos: dict[str, str] = {
            quitar_tildes(k.strip().casefold()): v.strip().lower()
            for k, v in cfg_prep.errores_frecuentes_directos.items()
        }

        # 4. Restauración de tildes clínicas inequívocas
        self._tildes_clinicas: dict[str, str] = {
            quitar_tildes(k.strip().casefold()): v.strip().lower()
            for k, v in cfg_prep.tildes_clinicas_inequivocas.items()
        }

        # 5. Conjunto de palabras protegidas (explícitas + modificadores gramaticales)
        protegidas: set[str] = {
            unicodedata.normalize("NFC", p.strip().casefold()) for p in cfg_prep.palabras_protegidas
        }
        mod = self._base.modificadores_doc
        listas_mod = [
            mod.negacion_pre,
            mod.negacion_post,
            mod.incertidumbre,
            mod.tiempo_pasado,
            mod.condicional,
            mod.terceros,
            mod.conectores_contraste,
            mod.conectores_correccion,
            mod.cuantificadores_intensidad.alta,
            mod.cuantificadores_intensidad.media,
            mod.cuantificadores_intensidad.baja,
        ]
        for lista in listas_mod:
            for frase in lista:
                for tok in frase.casefold().split():
                    if tok.isalpha() and tok not in self._errores_directos:
                        protegidas.add(unicodedata.normalize("NFC", tok))
        self._protegidas = frozenset(protegidas)

        # 6. Vocabulario clínico canónico para coincidencia exacta, sin tildes y fuzzy
        canonicos: dict[str, str] = {}
        for palabra in cfg_prep.vocabulario_clinico_canonico:
            limpia = unicodedata.normalize("NFC", palabra.strip().lower())
            canonicos[quitar_tildes(limpia)] = limpia

        # Extraer también unigramas canónicos limpios de banderas, síntomas y anatomía
        fuentes_canonicas: list[str] = []
        for br in self._base.banderas_rojas:
            fuentes_canonicas.extend(br.terminos)
            fuentes_canonicas.extend(br.expresiones_coloquiales)
            fuentes_canonicas.extend(br.descriptores_asociados)
        for sint in self._base.sintomas:
            fuentes_canonicas.extend(sint.sinonimos)
            fuentes_canonicas.extend(sint.coloquialismos)
        for parte in self._base.partes_cuerpo:
            fuentes_canonicas.append(parte.nombre)
            for sin_p in parte.sinonimos_coloquiales:
                if quitar_tildes(sin_p.casefold()) not in self._errores_directos:
                    fuentes_canonicas.append(sin_p)

        for frase in fuentes_canonicas:
            for tok in re.findall(r"[^\W\d_]+", frase.lower(), flags=re.UNICODE):
                tok_nfc = unicodedata.normalize("NFC", tok)
                sin_t = quitar_tildes(tok_nfc)
                if (
                    len(sin_t) >= self._params_fuzzy.min_longitud_token
                    and tok_nfc not in self._protegidas
                    and sin_t not in self._errores_directos
                    and sin_t not in canonicos
                ):
                    canonicos[sin_t] = self._tildes_clinicas.get(sin_t, tok_nfc)

        self._canonicos_por_sin_tilde = canonicos
        self._conjunto_canonicos_exactos = frozenset(canonicos.values())

        # Precomputar metadatos para búsqueda rápida en rapidfuzz
        self._candidatos_fuzzy: list[tuple[str, str, str, set[str]]] = [
            (
                sin_t,
                forma_canonica,
                clave_fonetica_es(sin_t),
                _grupo_inicial_es(sin_t),
            )
            for sin_t, forma_canonica in sorted(canonicos.items())
            if len(sin_t) >= self._params_fuzzy.min_longitud_token
        ]

        # 7. Conjunto de errores conocidos en /config para excluirlos del vocabulario general web
        errores_conocidos: set[str] = set(self._errores_directos.keys())
        for br in self._base.banderas_rojas:
            for frase_err in br.variantes_errores:
                for tok in re.findall(r"[^\W\d_]+", frase_err.lower(), flags=re.UNICODE):
                    sin_t = quitar_tildes(tok)
                    if sin_t not in self._canonicos_por_sin_tilde and tok not in self._protegidas:
                        errores_conocidos.add(sin_t)
        for sint in self._base.sintomas:
            for frase_err in sint.errores_comunes:
                for tok in re.findall(r"[^\W\d_]+", frase_err.lower(), flags=re.UNICODE):
                    sin_t = quitar_tildes(tok)
                    if sin_t not in self._canonicos_por_sin_tilde and tok not in self._protegidas:
                        errores_conocidos.add(sin_t)
        self._errores_conocidos_sin_tilde = frozenset(errores_conocidos)

        # Ruta del modelo spaCy local para consulta de vocabulario general español
        raiz_repo = Path(config_dir).resolve().parent
        self._spacy_dir_str = str(raiz_repo / self._base.config_doc.modelos_locales.spacy_dir)

    def _es_palabra_espanol_general(self, palabra_lower: str) -> bool:
        """Verifica si el token es una palabra válida del español general no errónea."""
        if palabra_lower in self._protegidas:
            return True
        sin_t = quitar_tildes(palabra_lower)
        if sin_t in self._errores_conocidos_sin_tilde or sin_t in self._tildes_clinicas:
            return False
        vocab_spacy = _cargar_vocabulario_general_spacy(self._spacy_dir_str)
        return palabra_lower in vocab_spacy

    def _es_conocida(self, palabra: str) -> bool:
        """Comprueba si una forma candidata ya existe en léxico protegido, clínico o general."""
        if palabra in self._protegidas or palabra in self._conjunto_canonicos_exactos:
            return True
        sin_t = quitar_tildes(palabra)
        if sin_t in self._canonicos_por_sin_tilde or sin_t in self._errores_directos:
            return True
        return self._es_palabra_espanol_general(palabra)

    def _reducir_letras_repetidas(self, palabra_lower: str) -> str:
        """Colapsa alargamientos expresivos respetando dígrafos válidos (`rr`, `ll`, `cc`)."""
        if (
            len(palabra_lower) <= 2
            or palabra_lower in self._protegidas
            or palabra_lower in self._conjunto_canonicos_exactos
        ):
            return palabra_lower
        if not _TRES_O_MAS_RE.search(palabra_lower) and self._es_conocida(palabra_lower):
            return palabra_lower

        actual = palabra_lower

        # 1. En español ninguna palabra inicia con 'rr'
        if actual.startswith("rr"):
            actual = re.sub(r"^r+", "r", actual)

        # 2. Tras consonante tampoco puede ir 'rr' en español (ej. sangrre -> sangre)
        actual = re.sub(r"([^aeiouáéíóúü])r{2,}", r"\1r", actual)

        # 3. Cualquier carácter repetido 3 o más veces
        def _colapsar_tres(match: re.Match[str]) -> str:
            ch = match.group(1)
            if ch in {"r", "l"}:
                return ch * 2
            return ch

        actual = _TRES_O_MAS_RE.sub(_colapsar_tres, actual)

        # Si quedó 'rr' o 'll' producto de >=3 repeticiones pero la forma simple es la válida
        if "rr" in actual and not self._es_conocida(actual):
            candidato_r = actual.replace("rr", "r")
            if self._es_conocida(candidato_r):
                actual = candidato_r
        if "ll" in actual and not self._es_conocida(actual):
            candidato_l = actual.replace("ll", "l")
            if self._es_conocida(candidato_l):
                actual = candidato_l

        # 4. Vocales duplicadas (salvo 'ee' en palabras válidas ya filtradas arriba como leer/creer)
        actual = _VOCALES_DOBLES_NO_EE_RE.sub(r"\1", actual)
        if "ee" in actual and not self._es_conocida(actual):
            actual = re.sub(r"e{2,}", "e", actual)

        # 5. Consonantes que jamás se duplican en español
        actual = _CONSONANTES_NO_DUPLICABLES_RE.sub(r"\1", actual)

        return actual

    def _buscar_mejor_candidato_clinico_fuzzy(
        self,
        palabra_lower: str,
    ) -> tuple[str, float] | None:
        """Busca el término clínico más cercano con rapidfuzz bajo restricciones fonéticas."""
        sin_t = quitar_tildes(palabra_lower)
        longitud = len(sin_t)
        if longitud < self._params_fuzzy.min_longitud_token:
            return None

        if longitud == 4:
            umbral_lex = self._params_fuzzy.umbral_longitud_4
        elif longitud <= 6:
            umbral_lex = self._params_fuzzy.umbral_longitud_5_6
        else:
            umbral_lex = self._params_fuzzy.umbral_longitud_7_mas

        fon_tok = clave_fonetica_es(sin_t)
        grupos_ini_tok = _grupo_inicial_es(sin_t)

        mejor_canonico: str | None = None
        mejor_score = 0.0

        for cand_sin_t, cand_canonico, fon_cand, grupos_ini_cand in self._candidatos_fuzzy:
            if abs(longitud - len(cand_sin_t)) > 2:
                continue

            sim_lex = DamerauLevenshtein.normalized_similarity(sin_t, cand_sin_t)
            if sim_lex < (self._params_fuzzy.umbral_lexico_con_fonetica_exacta - 0.05):
                continue

            sim_fon = (
                DamerauLevenshtein.normalized_similarity(fon_tok, fon_cand)
                if fon_tok and fon_cand
                else 0.0
            )
            misma_inicial = bool(grupos_ini_tok & grupos_ini_cand)

            # Exigir coincidencia de primera letra equivalente o similitud fonética muy alta
            if not misma_inicial and sim_fon < self._params_fuzzy.umbral_fonetico_alto:
                continue

            es_fonetica_exacta = (
                bool(fon_tok)
                and fon_tok == fon_cand
                and sim_lex >= self._params_fuzzy.umbral_lexico_con_fonetica_exacta
            )
            es_lexico_suficiente = sim_lex >= umbral_lex
            es_apoyo_fonetico = (
                misma_inicial
                and sim_fon >= self._params_fuzzy.umbral_fonetico_alto
                and sim_lex >= (umbral_lex - 0.06)
            )

            if not (es_lexico_suficiente or es_fonetica_exacta or es_apoyo_fonetico):
                continue

            score = round(0.65 * sim_lex + 0.35 * sim_fon, 4)
            if score > mejor_score:
                mejor_score = score
                mejor_canonico = cand_canonico

        if mejor_canonico is None:
            return None
        return mejor_canonico, min(0.94, max(0.70, mejor_score))

    def _normalizar_palabra(
        self,
        texto_nfc: str,
    ) -> tuple[str, str | None, float]:
        """Normaliza un token alfabético devolviendo `(forma_final, motivo, confianza)`."""
        minuscula = texto_nfc.lower()

        # 1. Abreviaturas directas antes de otras reglas (ej. xq, pq, kbza, tmb)
        if minuscula in self._abreviaturas:
            return self._abreviaturas[minuscula], "expansion_abreviatura", 0.99

        # 2. Reducción de letras repetidas
        reducida = self._reducir_letras_repetidas(minuscula)
        hubo_reduccion = reducida != minuscula

        # ¿Tras reducir repeticiones es una abreviatura (ej. "xqqq" -> "xq" -> "porque")?
        if reducida in self._abreviaturas:
            return self._abreviaturas[reducida], "expansion_abreviatura", 0.96

        # 3. Protección estricta de palabras válidas comunes del español
        if reducida in self._protegidas:
            if hubo_reduccion:
                return reducida, "reduccion_letras_repetidas", 0.97
            return reducida, None, 1.0

        sin_t = quitar_tildes(reducida)

        # 4. Errores frecuentes del dominio auditados en YAML
        if sin_t in self._errores_directos:
            destino = self._errores_directos[sin_t]
            conf = 0.93 if hubo_reduccion else 0.96
            return destino, "correccion_ortografica_dominio", conf

        # 5. Coincidencia exacta con término clínico canónico
        if reducida in self._conjunto_canonicos_exactos:
            if hubo_reduccion:
                return reducida, "reduccion_letras_repetidas", 0.97
            return reducida, None, 1.0

        # 6. Restauración de tilde clínica inequívoca o corrección de tilde errónea (maréo->mareo)
        if sin_t in self._tildes_clinicas:
            destino = self._tildes_clinicas[sin_t]
            if destino != reducida:
                return destino, "normalizacion_tilde_clinica", 0.98
            if hubo_reduccion:
                return destino, "reduccion_letras_repetidas", 0.97
            return destino, None, 1.0

        if sin_t in self._canonicos_por_sin_tilde:
            destino = self._canonicos_por_sin_tilde[sin_t]
            if destino != reducida:
                return destino, "normalizacion_tilde_clinica", 0.97
            if hubo_reduccion:
                return destino, "reduccion_letras_repetidas", 0.97
            return destino, None, 1.0

        # 7. Filtro de vocabulario general español (evita sobrecorregir palabras cotidianas)
        if self._es_palabra_espanol_general(reducida):
            if hubo_reduccion:
                return reducida, "reduccion_letras_repetidas", 0.95
            return reducida, None, 1.0

        # Si el usuario omitió o puso mal una tilde en palabra protegida (ej. "despues" / "razón")
        for prot in self._protegidas:
            if len(prot) >= 4 and quitar_tildes(prot) == sin_t:
                if hubo_reduccion:
                    return reducida, "reduccion_letras_repetidas", 0.95
                return reducida, None, 1.0

        # 8. Corrección ortográfica dirigida al dominio con rapidfuzz
        hallazgo = self._buscar_mejor_candidato_clinico_fuzzy(reducida)
        if hallazgo is not None:
            destino_fuzzy, confianza_fuzzy = hallazgo
            return destino_fuzzy, "correccion_ortografica_dominio", confianza_fuzzy

        # 9. Palabra desconocida fuera del dominio (ej. nombres propios): conservar en minúscula
        if hubo_reduccion:
            return reducida, "reduccion_letras_repetidas", 0.90
        return reducida, None, 1.0

    def preprocesar(self, texto: str) -> ResultadoPreprocesamiento:
        """Ejecuta el pipeline completo de preprocesamiento sobre `texto`.

        Conserva offsets exactos sobre `texto` y no emite nunca contenido del
        usuario hacia los logs del sistema (Regla Permanente 7).
        """
        if not texto:
            return ResultadoPreprocesamiento(
                texto_original=texto,
                texto_normalizado="",
                texto_sin_tildes="",
                tokens=[],
                correcciones=[],
            )

        texto_nfc, orig_starts, orig_ends = _normalizar_nfc_con_alineacion(texto)
        n = len(texto_nfc)
        pos = 0

        tokens: list[TokenPreprocesado] = []
        correcciones: list[RegistroCorreccion] = []

        while pos < n:
            ch = texto_nfc[pos]

            if ch.isspace():
                pos += 1
                continue

            # 1. ¿Coincide con un emoji clínico reconocible?
            emoji_detectado: str | None = None
            for emo_key in self._emojis_ordenados:
                if texto_nfc.startswith(emo_key, pos):
                    emoji_detectado = emo_key
                    break

            if emoji_detectado is not None:
                fin_nfc = pos + len(emoji_detectado)
                s_orig = orig_starts[pos]
                e_orig = orig_ends[fin_nfc - 1]
                frag_orig = texto[s_orig:e_orig]
                traduccion = self._emojis_map[emoji_detectado]

                tokens.append(
                    TokenPreprocesado(
                        indice=len(tokens),
                        texto_original=frag_orig,
                        texto_normalizado=traduccion,
                        forma_sin_tildes=quitar_tildes(traduccion),
                        start_char=s_orig,
                        end_char=e_orig,
                        tipo="emoji_traducido",
                        fue_corregido=True,
                    )
                )
                correcciones.append(
                    RegistroCorreccion(
                        original=frag_orig,
                        correccion=traduccion,
                        motivo="traduccion_emoji",
                        confianza=1.0,
                        start_char=s_orig,
                        end_char=e_orig,
                    )
                )
                pos = fin_nfc
                continue

            # 2. ¿Palabra alfabética?
            if _es_letra_palabra(ch):
                fin_nfc = pos + 1
                while fin_nfc < n and _es_letra_palabra(texto_nfc[fin_nfc]):
                    fin_nfc += 1

                s_orig = orig_starts[pos]
                e_orig = orig_ends[fin_nfc - 1]
                frag_orig = texto[s_orig:e_orig]
                frag_nfc = texto_nfc[pos:fin_nfc]

                normalizada, motivo, confianza = self._normalizar_palabra(frag_nfc)
                fue_corregido = motivo is not None

                tokens.append(
                    TokenPreprocesado(
                        indice=len(tokens),
                        texto_original=frag_orig,
                        texto_normalizado=normalizada,
                        forma_sin_tildes=quitar_tildes(normalizada),
                        start_char=s_orig,
                        end_char=e_orig,
                        tipo="palabra",
                        fue_corregido=fue_corregido,
                    )
                )
                if motivo is not None:
                    correcciones.append(
                        RegistroCorreccion(
                            original=frag_orig,
                            correccion=normalizada,
                            motivo=motivo,
                            confianza=confianza,
                            start_char=s_orig,
                            end_char=e_orig,
                        )
                    )
                pos = fin_nfc
                continue

            # 3. ¿Número entero o decimal (ej. temperatura 38.5 o 39,2)?
            if ch.isdigit():
                fin_nfc = pos + 1
                while fin_nfc < n:
                    if texto_nfc[fin_nfc].isdigit():
                        fin_nfc += 1
                    elif (
                        texto_nfc[fin_nfc] in {".", ","}
                        and fin_nfc + 1 < n
                        and texto_nfc[fin_nfc + 1].isdigit()
                    ):
                        fin_nfc += 1
                    else:
                        break

                s_orig = orig_starts[pos]
                e_orig = orig_ends[fin_nfc - 1]
                frag_orig = texto[s_orig:e_orig]
                frag_norm = texto_nfc[pos:fin_nfc].replace(",", ".")

                tokens.append(
                    TokenPreprocesado(
                        indice=len(tokens),
                        texto_original=frag_orig,
                        texto_normalizado=frag_norm,
                        forma_sin_tildes=frag_norm,
                        start_char=s_orig,
                        end_char=e_orig,
                        tipo="numero",
                        fue_corregido=False,
                    )
                )
                pos = fin_nfc
                continue

            # 4. ¿Signo de puntuación reconocido?
            if ch in _PUNTUACION_CHARS:
                fin_nfc = pos + 1
                # Colapsar signos repetidos exagerados (ej. "???" -> "?", "!!!" -> "!")
                while fin_nfc < n and texto_nfc[fin_nfc] == ch and ch in {"?", "!", ".", ","}:
                    fin_nfc += 1

                s_orig = orig_starts[pos]
                e_orig = orig_ends[fin_nfc - 1]
                frag_orig = texto[s_orig:e_orig]

                tokens.append(
                    TokenPreprocesado(
                        indice=len(tokens),
                        texto_original=frag_orig,
                        texto_normalizado=ch,
                        forma_sin_tildes=ch,
                        start_char=s_orig,
                        end_char=e_orig,
                        tipo="puntuacion",
                        fue_corregido=len(frag_orig) > 1,
                    )
                )
                pos = fin_nfc
                continue

            # 5. Emojis no reconocibles u otros símbolos decorativos -> se eliminan
            fin_nfc = pos + 1
            if _es_codepoint_emoji_o_modificador(ch):
                while fin_nfc < n and _es_codepoint_emoji_o_modificador(texto_nfc[fin_nfc]):
                    fin_nfc += 1

            s_orig = orig_starts[pos]
            e_orig = orig_ends[fin_nfc - 1]
            frag_orig = texto[s_orig:e_orig]
            correcciones.append(
                RegistroCorreccion(
                    original=frag_orig,
                    correccion="",
                    motivo="emoji_o_simbolo_eliminado",
                    confianza=1.0,
                    start_char=s_orig,
                    end_char=e_orig,
                )
            )
            pos = fin_nfc

        texto_normalizado = _ensamblar_texto_tokens(
            [t.texto_normalizado for t in tokens],
            [t.tipo for t in tokens],
        )
        texto_sin_tildes = quitar_tildes(texto_normalizado)

        # Log estrictamente anónimo (Regla 7: jamás registrar texto ni tokens del usuario)
        logger.debug(
            "preprocesamiento_completado tokens=%d correcciones=%d",
            len(tokens),
            len(correcciones),
        )

        return ResultadoPreprocesamiento(
            texto_original=texto,
            texto_normalizado=texto_normalizado,
            texto_sin_tildes=texto_sin_tildes,
            tokens=tokens,
            correcciones=correcciones,
        )


def _ensamblar_texto_tokens(textos: list[str], tipos: list[TipoToken]) -> str:
    """Reconstruye una oración normalizada con espaciado tipográfico limpio."""
    if not textos:
        return ""

    partes: list[str] = []
    for idx, (tok, tipo) in enumerate(zip(textos, tipos, strict=True)):
        if idx == 0:
            partes.append(tok)
            continue

        prev_tok = textos[idx - 1]
        prev_tipo = tipos[idx - 1]

        if tipo == "puntuacion" and tok in _SIN_ESPACIO_ANTES:
            partes.append(tok)
        elif prev_tipo == "puntuacion" and prev_tok in _SIN_ESPACIO_DESPUES:
            partes.append(tok)
        else:
            partes.append(" ")
            partes.append(tok)

    return "".join(partes)


@lru_cache(maxsize=1)
def _obtener_preprocesador_default() -> PreprocesadorClinico:
    """Obtiene instancia singleton del preprocesador con la configuración por defecto."""
    return PreprocesadorClinico()


def preprocesar(
    texto: str,
    preprocesador: PreprocesadorClinico | None = None,
) -> ResultadoPreprocesamiento:
    """Función principal de preprocesamiento clínico robusto con trazabilidad.

    Args:
        texto: Mensaje espontáneo del usuario (con o sin puntuación, errores o emojis).
        preprocesador: Instancia opcional personalizada de `PreprocesadorClinico`.

    Returns:
        `ResultadoPreprocesamiento` con `texto_normalizado`, `texto_sin_tildes`,
        `tokens` (incluyendo `start_char` y `end_char` exactos) y `correcciones`.
    """
    instancia = preprocesador if preprocesador is not None else _obtener_preprocesador_default()
    return instancia.preprocesar(texto)
