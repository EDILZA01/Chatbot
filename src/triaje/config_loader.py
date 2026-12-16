"""Cargador y validador estricto de la base de conocimiento YAML en `/config`.

Valida mediante Pydantic v2:
- Sintaxis YAML bien formada y codificación UTF-8.
- Campos obligatorios, tipos estrictos y prohibición de claves desconocidas.
- Unicidad de identificadores (`id`) dentro de cada archivo y de forma global.
- Ausencia de términos repetidos dentro de banderas rojas, dentro de síntomas
  y de forma cruzada entre banderas rojas y síntomas no críticos.
- Integridad referencial entre síntomas, partes del cuerpo y banderas rojas.
- Invariantes de seguridad (modo offline, prohibición de logs con PII y
  presencia de avisos legales en alertas).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

DEFAULT_CONFIG_DIR = Path(__file__).resolve().parent.parent.parent / "config"

_ESPACIOS_RE = re.compile(r"\s+")
_SNOMED_RE = re.compile(r"^\d{5,18}$")


class ErrorConfiguracionTriaje(ValueError):
    """Error legible de validación o carga de archivos YAML de configuración."""


def normalizar_clave_lexica(texto: str) -> str:
    """Normaliza una expresión léxica para detección determinista de duplicados."""
    limpio = _ESPACIOS_RE.sub(" ", texto.strip()).casefold()
    return limpio


def _validar_lista_textos_no_vacios(valores: list[str], nombre_campo: str) -> list[str]:
    """Garantiza que una lista contenga elementos de texto no vacíos y sin duplicados locales."""
    if not valores:
        raise ValueError(f"La lista '{nombre_campo}' no puede estar vacía.")

    limpios: list[str] = []
    vistos: set[str] = set()
    for item in valores:
        texto = item.strip()
        if not texto:
            raise ValueError(f"La lista '{nombre_campo}' contiene una cadena vacía.")
        clave = normalizar_clave_lexica(texto)
        if clave in vistos:
            raise ValueError(
                f"Término duplicado '{texto}' dentro de la misma lista '{nombre_campo}'."
            )
        vistos.add(clave)
        limpios.append(texto)
    return limpios


def _validar_snomed(codigo: str | None) -> str | None:
    """Valida el formato numérico de un código SNOMED CT opcional."""
    if codigo is None:
        return None
    limpio = codigo.strip()
    if not _SNOMED_RE.match(limpio):
        raise ValueError(
            f"El código SNOMED '{codigo}' es inválido; debe contener entre 5 y 18 dígitos."
        )
    return limpio


class ModeloEstricto(BaseModel):
    """Modelo base con validación estricta y rechazo de campos no declarados."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# ---------------------------------------------------------------------------
# 1. Banderas rojas (banderas_rojas.yaml)
# ---------------------------------------------------------------------------


class BanderaRojaConfig(ModeloEstricto):
    """Definición de una bandera roja clínica de emergencia."""

    id: str = Field(min_length=3)
    nombre: str = Field(min_length=3)
    snomed_code: str | None = None
    terminos: list[str] = Field(min_length=1)
    expresiones_coloquiales: list[str] = Field(min_length=1)
    variantes_errores: list[str] = Field(min_length=1)
    descriptores_asociados: list[str] = Field(min_length=1)
    confianza_minima: float = Field(gt=0.0, le=1.0)
    requiere_confirmacion: bool

    @field_validator("snomed_code")
    @classmethod
    def _check_snomed(cls, valor: str | None) -> str | None:
        return _validar_snomed(valor)

    @field_validator(
        "terminos",
        "expresiones_coloquiales",
        "variantes_errores",
        "descriptores_asociados",
    )
    @classmethod
    def _check_listas(cls, valor: list[str], info: Any) -> list[str]:
        return _validar_lista_textos_no_vacios(valor, str(info.field_name))

    @model_validator(mode="after")
    def _check_sin_duplicados_internos(self) -> BanderaRojaConfig:
        vistos: dict[str, str] = {}
        for campo in ("terminos", "expresiones_coloquiales", "variantes_errores"):
            for expresion in getattr(self, campo):
                clave = normalizar_clave_lexica(expresion)
                if clave in vistos:
                    raise ValueError(
                        f"En la bandera roja '{self.id}', la expresión '{expresion}' "
                        f"está repetida entre '{vistos[clave]}' y '{campo}'."
                    )
                vistos[clave] = campo
        return self

    def todas_las_expresiones(self) -> list[str]:
        """Devuelve todas las expresiones activadoras de la bandera roja."""
        return [*self.terminos, *self.expresiones_coloquiales, *self.variantes_errores]


class BanderasRojasArchivo(ModeloEstricto):
    """Estructura raíz de `banderas_rojas.yaml`."""

    version: str = Field(min_length=1)
    nota_academica: str | None = None
    banderas_rojas: list[BanderaRojaConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_unicidad_banderas(self) -> BanderasRojasArchivo:
        ids_vistos: set[str] = set()
        terminos_vistos: dict[str, str] = {}

        for br in self.banderas_rojas:
            if br.id in ids_vistos:
                raise ValueError(f"ID de bandera roja duplicado: '{br.id}'.")
            ids_vistos.add(br.id)

            for expr in br.todas_las_expresiones():
                clave = normalizar_clave_lexica(expr)
                if clave in terminos_vistos:
                    raise ValueError(
                        f"Término duplicado entre banderas rojas: '{expr}' aparece en "
                        f"'{terminos_vistos[clave]}' y en '{br.id}'."
                    )
                terminos_vistos[clave] = br.id
        return self


# ---------------------------------------------------------------------------
# 2. Síntomas no críticos (sintomas.yaml)
# ---------------------------------------------------------------------------


class SintomaConfig(ModeloEstricto):
    """Definición de un síntoma orientativo no crítico."""

    id: str = Field(min_length=3)
    nombre: str = Field(min_length=3)
    snomed_code: str | None = None
    sinonimos: list[str] = Field(min_length=1)
    coloquialismos: list[str] = Field(min_length=1)
    errores_comunes: list[str] = Field(min_length=1)
    parte_cuerpo: str = Field(min_length=2)
    especialidad_sugerida: str = Field(min_length=3)
    peso_riesgo: float = Field(ge=0.0, le=1.0)

    @field_validator("snomed_code")
    @classmethod
    def _check_snomed(cls, valor: str | None) -> str | None:
        return _validar_snomed(valor)

    @field_validator("sinonimos", "coloquialismos", "errores_comunes")
    @classmethod
    def _check_listas(cls, valor: list[str], info: Any) -> list[str]:
        return _validar_lista_textos_no_vacios(valor, str(info.field_name))

    @model_validator(mode="after")
    def _check_sin_duplicados_internos(self) -> SintomaConfig:
        vistos: dict[str, str] = {}
        for campo in ("sinonimos", "coloquialismos", "errores_comunes"):
            for expresion in getattr(self, campo):
                clave = normalizar_clave_lexica(expresion)
                if clave in vistos:
                    raise ValueError(
                        f"En el síntoma '{self.id}', la expresión '{expresion}' "
                        f"está repetida entre '{vistos[clave]}' y '{campo}'."
                    )
                vistos[clave] = campo
        return self

    def todas_las_expresiones(self) -> list[str]:
        """Devuelve todas las expresiones léxicas asociadas al síntoma."""
        expresiones = [
            self.nombre,
            *self.sinonimos,
            *self.coloquialismos,
            *self.errores_comunes,
        ]
        resultado: list[str] = []
        vistos: set[str] = set()
        for expr in expresiones:
            clave = normalizar_clave_lexica(expr)
            if clave not in vistos:
                vistos.add(clave)
                resultado.append(expr)
        return resultado


class SintomasArchivo(ModeloEstricto):
    """Estructura raíz de `sintomas.yaml`."""

    version: str = Field(min_length=1)
    sintomas: list[SintomaConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_unicidad_sintomas(self) -> SintomasArchivo:
        ids_vistos: set[str] = set()
        terminos_vistos: dict[str, str] = {}

        for sint in self.sintomas:
            if sint.id in ids_vistos:
                raise ValueError(f"ID de síntoma duplicado: '{sint.id}'.")
            ids_vistos.add(sint.id)

            for expr in sint.todas_las_expresiones():
                clave = normalizar_clave_lexica(expr)
                if clave in terminos_vistos:
                    raise ValueError(
                        f"Término duplicado entre síntomas: '{expr}' aparece en "
                        f"'{terminos_vistos[clave]}' y en '{sint.id}'."
                    )
                terminos_vistos[clave] = sint.id
        return self


# ---------------------------------------------------------------------------
# 3. Partes del cuerpo (partes_cuerpo.yaml)
# ---------------------------------------------------------------------------


class ParteCuerpoConfig(ModeloEstricto):
    """Región anatómica y su vinculación con banderas rojas."""

    id: str = Field(min_length=2)
    nombre: str = Field(min_length=2)
    snomed_code: str | None = None
    sinonimos_coloquiales: list[str] = Field(min_length=1)
    banderas_rojas_relacionadas: list[str] = Field(default_factory=list)

    @field_validator("snomed_code")
    @classmethod
    def _check_snomed(cls, valor: str | None) -> str | None:
        return _validar_snomed(valor)

    @field_validator("sinonimos_coloquiales")
    @classmethod
    def _check_sinonimos(cls, valor: list[str]) -> list[str]:
        return _validar_lista_textos_no_vacios(valor, "sinonimos_coloquiales")


class PartesCuerpoArchivo(ModeloEstricto):
    """Estructura raíz de `partes_cuerpo.yaml`."""

    version: str = Field(min_length=1)
    partes_cuerpo: list[ParteCuerpoConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_unicidad_partes(self) -> PartesCuerpoArchivo:
        ids_vistos: set[str] = set()
        sinonimos_vistos: dict[str, str] = {}

        for parte in self.partes_cuerpo:
            if parte.id in ids_vistos:
                raise ValueError(f"ID de parte del cuerpo duplicado: '{parte.id}'.")
            ids_vistos.add(parte.id)

            for sin in parte.sinonimos_coloquiales:
                clave = normalizar_clave_lexica(sin)
                if clave in sinonimos_vistos:
                    raise ValueError(
                        f"Sinónimo anatómico duplicado: '{sin}' aparece en "
                        f"'{sinonimos_vistos[clave]}' y en '{parte.id}'."
                    )
                sinonimos_vistos[clave] = parte.id
        return self


# ---------------------------------------------------------------------------
# 4. Modificadores lingüísticos (modificadores.yaml)
# ---------------------------------------------------------------------------


class CuantificadoresIntensidadConfig(ModeloEstricto):
    """Escala léxica de cuantificadores de intensidad."""

    alta: list[str] = Field(min_length=1)
    media: list[str] = Field(min_length=1)
    baja: list[str] = Field(min_length=1)

    @field_validator("alta", "media", "baja")
    @classmethod
    def _check_niveles(cls, valor: list[str], info: Any) -> list[str]:
        nombre = f"cuantificadores_intensidad.{info.field_name}"
        return _validar_lista_textos_no_vacios(valor, nombre)


class ModificadoresArchivo(ModeloEstricto):
    """Estructura raíz de `modificadores.yaml`."""

    version: str = Field(min_length=1)
    negacion_pre: list[str] = Field(min_length=1)
    negacion_post: list[str] = Field(min_length=1)
    incertidumbre: list[str] = Field(min_length=1)
    tiempo_pasado: list[str] = Field(min_length=1)
    condicional: list[str] = Field(min_length=1)
    terceros: list[str] = Field(min_length=1)
    cuantificadores_intensidad: CuantificadoresIntensidadConfig
    conectores_contraste: list[str] = Field(min_length=1)
    conectores_correccion: list[str] = Field(min_length=1)

    @field_validator(
        "negacion_pre",
        "negacion_post",
        "incertidumbre",
        "tiempo_pasado",
        "condicional",
        "terceros",
        "conectores_contraste",
        "conectores_correccion",
    )
    @classmethod
    def _check_listas_mod(cls, valor: list[str], info: Any) -> list[str]:
        return _validar_lista_textos_no_vacios(valor, str(info.field_name))


# ---------------------------------------------------------------------------
# 5. Configuración operativa y umbrales (config.yaml)
# ---------------------------------------------------------------------------


class SistemaConfig(ModeloEstricto):
    """Parámetros globales invariantes del sistema."""

    nombre: str = Field(min_length=3)
    idioma: str = Field(min_length=2)
    semilla_global: int = Field(ge=0)
    modo_offline_obligatorio: bool
    guardar_texto_usuario_en_logs: bool

    @model_validator(mode="after")
    def _check_reglas_seguridad(self) -> SistemaConfig:
        if self.guardar_texto_usuario_en_logs:
            raise ValueError(
                "Violación de Regla 7: 'guardar_texto_usuario_en_logs' debe ser siempre false."
            )
        if not self.modo_offline_obligatorio:
            raise ValueError(
                "Violación de Regla 4: 'modo_offline_obligatorio' debe ser siempre true."
            )
        return self


class ModelosLocalesConfig(ModeloEstricto):
    """Rutas locales de los modelos NLP predescargados."""

    spacy_dir: str = Field(min_length=3)
    sentence_transformer_dir: str = Field(min_length=3)
    habilitar_apoyo_semantico: bool


class UmbralesConfig(ModeloEstricto):
    """Umbrales numéricos para coincidencia difusa, semántica y reglas."""

    fuzzy_similitud_minima: float = Field(ge=50.0, le=100.0)
    fuzzy_longitud_minima_token: int = Field(ge=3, le=15)
    semantico_similitud_minima: float = Field(gt=0.0, le=1.0)
    confianza_bandera_roja_default: float = Field(gt=0.0, le=1.0)
    riesgo_acumulado_alerta_moderada: float = Field(gt=0.0, le=5.0)
    escalar_ante_incertidumbre: bool


class ConversacionConfig(ModeloEstricto):
    """Límites de interacción conversacional."""

    max_turnos: int = Field(ge=1, le=50)
    max_intentos_aclaracion: int = Field(ge=1, le=10)
    longitud_maxima_mensaje_caracteres: int = Field(ge=50, le=10000)


class ApiConfig(ModeloEstricto):
    """Límites de transporte y orígenes permitidos para la API web."""

    cors_origins: list[str] = Field(default_factory=list)
    rate_limit_requests: int = Field(default=30, ge=1, le=10000)
    rate_limit_window_seconds: int = Field(default=60, ge=1, le=3600)

    @field_validator("cors_origins")
    @classmethod
    def _validar_origenes_cors(cls, origenes: list[str]) -> list[str]:
        normalizados: list[str] = []
        vistos: set[str] = set()
        for origen in origenes:
            valor = origen.strip().rstrip("/")
            parsed = urlsplit(valor)
            try:
                puerto = parsed.port
            except ValueError as exc:
                raise ValueError(f"Origen CORS inválido: '{origen}'.") from exc
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.username is not None
                or parsed.password is not None
                or parsed.path
                or parsed.query
                or parsed.fragment
                or valor == "*"
            ):
                raise ValueError(
                    "Cada origen CORS debe ser un origen HTTP(S) explícito, "
                    "sin ruta ni credenciales."
                )
            origen_normalizado = f"{parsed.scheme}://{parsed.hostname}"
            if puerto is not None:
                origen_normalizado += f":{puerto}"
            clave = origen_normalizado.casefold()
            if clave not in vistos:
                vistos.add(clave)
                normalizados.append(origen_normalizado)
        return normalizados


class LineaEmergenciaConfig(ModeloEstricto):
    """Línea telefónica oficial de emergencia."""

    numero: str = Field(min_length=2, max_length=20)
    nombre: str = Field(min_length=3)


class TelefonosEmergenciaConfig(ModeloEstricto):
    """Directorio configurable de teléfonos de emergencia."""

    pais: str = Field(min_length=2)
    samu: LineaEmergenciaConfig
    bomberos: LineaEmergenciaConfig
    minsa_salud: LineaEmergenciaConfig
    policia: LineaEmergenciaConfig


class DepuracionConfig(ModeloEstricto):
    """Banderas seguras de observabilidad sin PII."""

    incluir_traza_reglas_en_respuesta: bool
    registrar_metricas_latencia: bool
    nivel_log: Literal["DEBUG", "INFO", "WARNING", "ERROR"]


class ConfigGeneralArchivo(ModeloEstricto):
    """Estructura raíz de `config.yaml`."""

    version: str = Field(min_length=1)
    sistema: SistemaConfig
    modelos_locales: ModelosLocalesConfig
    umbrales: UmbralesConfig
    conversacion: ConversacionConfig
    telefonos_emergencia: TelefonosEmergenciaConfig
    depuracion: DepuracionConfig
    debug: bool = False
    api: ApiConfig = Field(default_factory=ApiConfig)


# ---------------------------------------------------------------------------
# 6. Plantillas NLG y avisos legales (mensajes.yaml)
# ---------------------------------------------------------------------------


class AvisosLegalesConfig(ModeloEstricto):
    """Textos obligatorios de descargo médico-legal (Regla 1)."""

    inicio_conversacion: str = Field(min_length=20)
    recordatorio_alerta: str = Field(min_length=20)


class PlantillaNivelConfig(ModeloEstricto):
    """Estructura de plantilla de salida por nivel de triaje."""

    titulo: str = Field(min_length=5)
    cuerpo: str = Field(min_length=20)
    cierre: str = Field(min_length=10)
    aperturas: list[str] = Field(default_factory=list)

    @field_validator("aperturas")
    @classmethod
    def _check_aperturas(cls, valor: list[str]) -> list[str]:
        if any(not apertura.strip() for apertura in valor):
            raise ValueError("Las variantes de apertura no pueden estar vacías.")
        return valor

    @model_validator(mode="after")
    def _check_recordatorio_legal(self) -> PlantillaNivelConfig:
        texto_total = f"{self.cuerpo} {self.cierre}".casefold()
        tiene_placeholder = "{recordatorio_alerta}" in texto_total
        tiene_mencion_explicita = "diagnóstico" in texto_total or "orientación" in texto_total
        if not (tiene_placeholder or tiene_mencion_explicita):
            raise ValueError(
                f"Violación de Regla 1 en plantilla '{self.titulo}': toda alerta debe incluir "
                "'{recordatorio_alerta}' o un aviso explícito de no diagnóstico."
            )
        return self


class SituacionesConversacionalesConfig(ModeloEstricto):
    """Plantillas de diálogo para conducción segura de la entrevista."""

    saludo_inicial: str = Field(min_length=10)
    confirmacion_bandera_roja: str = Field(min_length=10)
    aclaracion_ambiguedad: str = Field(min_length=10)
    consulta_tercero: str = Field(min_length=10)
    mensaje_vacio_o_ilegible: str = Field(min_length=10)
    rechazo_contar_sintomas: str = Field(min_length=10)
    ausencia_de_malestar: str = Field(min_length=10)
    espera_activa_sin_sintomas: str = Field(min_length=10)
    limite_turnos_alcanzado: str = Field(min_length=10)


class MensajesArchivo(ModeloEstricto):
    """Estructura raíz de `mensajes.yaml`."""

    version: str = Field(min_length=1)
    avisos_legales: AvisosLegalesConfig
    plantillas_nivel: dict[str, PlantillaNivelConfig]
    situaciones_conversacionales: SituacionesConversacionalesConfig

    @model_validator(mode="after")
    def _check_niveles_obligatorios(self) -> MensajesArchivo:
        niveles_nlg = ("EMERGENCIA", "URGENTE", "MODERADO", "LEVE")
        requeridos = set(niveles_nlg) | {"NO_EMERGENCIA"}
        faltantes = requeridos - set(self.plantillas_nivel.keys())
        if faltantes:
            lista = ", ".join(sorted(faltantes))
            raise ValueError(f"Faltan plantillas obligatorias en 'plantillas_nivel': {lista}.")
        for nivel in niveles_nlg:
            plantilla = self.plantillas_nivel[nivel]
            placeholders = {"{apertura}", "{resumen}"}
            placeholders.add("{telefonos}" if nivel == "EMERGENCIA" else "{tel_samu}")
            if nivel != "EMERGENCIA":
                placeholders.add("{especialidad}")
            faltantes_plantilla = {
                placeholder for placeholder in placeholders if placeholder not in plantilla.cuerpo
            }
            if faltantes_plantilla or not plantilla.aperturas:
                raise ValueError(
                    f"La plantilla NLG '{nivel}' requiere aperturas y placeholders "
                    f"{', '.join(sorted(placeholders))}."
                )
            if nivel not in plantilla.titulo:
                raise ValueError(
                    f"El título de la plantilla NLG '{nivel}' debe conservar el nivel."
                )
        return self


# ---------------------------------------------------------------------------
# 6b. Preprocesamiento y protección léxica (preprocesamiento.yaml)
# ---------------------------------------------------------------------------


class ParametrosFuzzyPreprocConfig(ModeloEstricto):
    """Parámetros por longitud y similitud fonética para rapidfuzz."""

    min_longitud_token: int = Field(ge=3, le=10)
    umbral_longitud_4: float = Field(ge=0.5, le=1.0)
    umbral_longitud_5_6: float = Field(ge=0.5, le=1.0)
    umbral_longitud_7_mas: float = Field(ge=0.5, le=1.0)
    umbral_fonetico_alto: float = Field(ge=0.5, le=1.0)
    umbral_lexico_con_fonetica_exacta: float = Field(ge=0.5, le=1.0)


class PreprocesamientoArchivo(ModeloEstricto):
    """Estructura raíz de `preprocesamiento.yaml`."""

    version: str = Field(min_length=1)
    emojis_clinicos: dict[str, str] = Field(min_length=1)
    abreviaturas: dict[str, str] = Field(min_length=1)
    errores_frecuentes_directos: dict[str, str] = Field(min_length=1)
    vocabulario_clinico_canonico: list[str] = Field(min_length=1)
    tildes_clinicas_inequivocas: dict[str, str] = Field(min_length=1)
    palabras_protegidas: list[str] = Field(min_length=20)
    parametros_fuzzy: ParametrosFuzzyPreprocConfig

    @field_validator("vocabulario_clinico_canonico", "palabras_protegidas")
    @classmethod
    def _check_listas_preproc(cls, valor: list[str], info: Any) -> list[str]:
        return _validar_lista_textos_no_vacios(valor, str(info.field_name))

    @model_validator(mode="after")
    def _check_sin_colision_protegidas(self) -> PreprocesamientoArchivo:
        protegidas = {normalizar_clave_lexica(p) for p in self.palabras_protegidas}
        for abrev in self.abreviaturas:
            if normalizar_clave_lexica(abrev) in protegidas:
                raise ValueError(
                    f"Conflicto en preprocesamiento.yaml: la abreviatura '{abrev}' "
                    "también figura en 'palabras_protegidas'."
                )
        for err in self.errores_frecuentes_directos:
            if normalizar_clave_lexica(err) in protegidas:
                raise ValueError(
                    f"Conflicto en preprocesamiento.yaml: el error '{err}' "
                    "también figura en 'palabras_protegidas'."
                )
        return self


# ---------------------------------------------------------------------------
# 7. Agregado completo con validación cruzada entre archivos
# ---------------------------------------------------------------------------


class ClinicaDatosConfig(ModeloEstricto):
    """Identidad, horarios y contactos institucionales de la clínica."""

    nombre_comercial: str = Field(min_length=2)
    denominacion_completa: str = Field(min_length=5)
    lema: str = Field(min_length=5)
    categoria: str = Field(min_length=2)
    ciudad: str = Field(min_length=2)
    direccion: str = Field(min_length=5)
    horario_emergencias: str = Field(min_length=5)
    horario_consulta_externa: str = Field(min_length=5)
    central_citas: str = Field(min_length=4)
    whatsapp_citas: str = Field(min_length=4)
    topico_emergencias: str = Field(min_length=4)
    documentos_cita: list[str] = Field(min_length=1)
    nota_emergencia_ley: str = Field(min_length=10)


class ExclusionClinicaConfig(ModeloEstricto):
    """Especialidad o cuadro fuera de dominio con su destino de derivación."""

    especialidad: str = Field(min_length=3)
    ejemplos: list[str] = Field(min_length=1)
    destino: str = Field(min_length=5)


class ReglasContenidoConfig(ModeloEstricto):
    """Límites explícitos anti-alucinación para el asistente."""

    no_permitido: list[str] = Field(min_length=1)


class ClinicaVitalCorArchivo(ModeloEstricto):
    """Estructura raíz de `clinica_vitalcor.yaml`."""

    version: str = Field(min_length=1)
    clinica: ClinicaDatosConfig
    unidades_disponibles: list[str] = Field(min_length=1)
    examenes_disponibles: list[str] = Field(min_length=1)
    exclusiones: dict[str, ExclusionClinicaConfig] = Field(min_length=1)
    reglas_contenido: ReglasContenidoConfig


class BaseConocimientoTriaje(ModeloEstricto):
    """Contenedor maestro validado de todos los archivos YAML de `/config`."""

    banderas_rojas_doc: BanderasRojasArchivo
    sintomas_doc: SintomasArchivo
    partes_cuerpo_doc: PartesCuerpoArchivo
    modificadores_doc: ModificadoresArchivo
    config_doc: ConfigGeneralArchivo
    mensajes_doc: MensajesArchivo
    preprocesamiento_doc: PreprocesamientoArchivo
    clinica_doc: ClinicaVitalCorArchivo | None = None

    @property
    def banderas_rojas(self) -> list[BanderaRojaConfig]:
        """Lista validada de banderas rojas."""
        return self.banderas_rojas_doc.banderas_rojas

    @property
    def sintomas(self) -> list[SintomaConfig]:
        """Lista validada de síntomas no críticos."""
        return self.sintomas_doc.sintomas

    @property
    def partes_cuerpo(self) -> list[ParteCuerpoConfig]:
        """Lista validada de partes del cuerpo."""
        return self.partes_cuerpo_doc.partes_cuerpo

    @model_validator(mode="after")
    def _validar_integridad_cruzada(self) -> BaseConocimientoTriaje:
        # 1. Unicidad global de IDs entre entidades clínicas y anatómicas
        registro_ids: dict[str, str] = {}
        for br in self.banderas_rojas:
            registro_ids[br.id] = "banderas_rojas.yaml"

        for sint in self.sintomas:
            if sint.id in registro_ids:
                raise ValueError(
                    f"ID duplicado entre archivos: '{sint.id}' existe en "
                    f"{registro_ids[sint.id]} y en sintomas.yaml."
                )
            registro_ids[sint.id] = "sintomas.yaml"

        for parte in self.partes_cuerpo:
            if parte.id in registro_ids:
                raise ValueError(
                    f"ID duplicado entre archivos: '{parte.id}' existe en "
                    f"{registro_ids[parte.id]} y en partes_cuerpo.yaml."
                )
            registro_ids[parte.id] = "partes_cuerpo.yaml"

        # 2. Integridad referencial anatómica y de banderas rojas
        ids_partes = {p.id for p in self.partes_cuerpo}
        ids_banderas = {b.id for b in self.banderas_rojas}

        for sint in self.sintomas:
            if sint.parte_cuerpo not in ids_partes:
                raise ValueError(
                    f"Referencia anatómica inválida en síntoma '{sint.id}': "
                    f"la parte del cuerpo '{sint.parte_cuerpo}' no existe en partes_cuerpo.yaml."
                )

        for parte in self.partes_cuerpo:
            for br_id in parte.banderas_rojas_relacionadas:
                if br_id not in ids_banderas:
                    raise ValueError(
                        f"Referencia inválida en parte del cuerpo '{parte.id}': "
                        f"la bandera roja '{br_id}' no existe en banderas_rojas.yaml."
                    )

        # 3. Prohibición estricta de términos repetidos entre banderas rojas y síntomas
        mapa_banderas: dict[str, tuple[str, str]] = {}
        for br in self.banderas_rojas:
            for expr in br.todas_las_expresiones():
                clave = normalizar_clave_lexica(expr)
                mapa_banderas[clave] = (br.id, expr)

        for sint in self.sintomas:
            for expr in sint.todas_las_expresiones():
                clave = normalizar_clave_lexica(expr)
                if clave in mapa_banderas:
                    br_id, expr_br = mapa_banderas[clave]
                    raise ValueError(
                        f"Colisión léxica prohibida entre bandera roja y síntoma: "
                        f"el término '{expr}' (síntoma '{sint.id}') coincide con "
                        f"'{expr_br}' (bandera roja '{br_id}')."
                    )

        return self


# ---------------------------------------------------------------------------
# Funciones públicas de lectura y validación con mensajes claros
# ---------------------------------------------------------------------------


def _leer_yaml(ruta: Path) -> dict[str, Any]:
    """Lee un archivo YAML en UTF-8 y verifica que su raíz sea un mapeo."""
    if not ruta.exists():
        raise ErrorConfiguracionTriaje(
            f"Archivo de configuración faltante: '{ruta.name}' (ruta esperada: {ruta})."
        )

    try:
        contenido = ruta.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ErrorConfiguracionTriaje(
            f"Error de codificación en '{ruta.name}': el archivo debe estar en UTF-8 válido."
        ) from exc

    try:
        datos = yaml.safe_load(contenido)
    except yaml.YAMLError as exc:
        detalle = str(exc)
        mark = getattr(exc, "problem_mark", None)
        if mark is not None:
            detalle = (
                f"línea {mark.line + 1}, columna {mark.column + 1}: "
                f"{getattr(exc, 'problem', 'sintaxis YAML inválida')}"
            )
        raise ErrorConfiguracionTriaje(f"YAML mal formado en '{ruta.name}' ({detalle}).") from exc

    if not isinstance(datos, dict):
        raise ErrorConfiguracionTriaje(
            f"Estructura inválida en '{ruta.name}': "
            "la raíz del YAML debe ser un diccionario/objeto."
        )
    return datos


def _formatear_error_pydantic(nombre_archivo: str, exc: ValidationError) -> str:
    """Convierte un `ValidationError` de Pydantic en mensajes claros en español."""
    lineas = [f"Error de validación en '{nombre_archivo}':"]
    for err in exc.errors():
        ubicacion = " -> ".join(str(p) for p in err.get("loc", ())) or "raíz"
        tipo = err.get("type", "")
        msg = err.get("msg", "valor inválido")

        if tipo == "missing":
            detalle = f"Falta el campo obligatorio '{ubicacion}'."
        elif tipo == "extra_forbidden":
            detalle = f"Campo desconocido no permitido '{ubicacion}'."
        else:
            detalle = f"En '{ubicacion}': {msg}"
        lineas.append(f"  - {detalle}")
    return "\n".join(lineas)


def _validar_modelo(
    modelo_cls: type[ModeloEstricto],
    datos: dict[str, Any],
    nombre_archivo: str,
) -> Any:
    """Instancia un modelo Pydantic traduciendo errores a `ErrorConfiguracionTriaje`."""
    try:
        return modelo_cls.model_validate(datos)
    except ValidationError as exc:
        raise ErrorConfiguracionTriaje(_formatear_error_pydantic(nombre_archivo, exc)) from exc


def cargar_base_conocimiento(
    config_dir: Path | str = DEFAULT_CONFIG_DIR,
    min_banderas_produccion: int = 12,
) -> BaseConocimientoTriaje:
    """Carga y valida integralmente todos los archivos YAML de `/config`.

    Args:
        config_dir: Carpeta donde residen los 6 archivos YAML.
        min_banderas_produccion: Cantidad mínima exigida de banderas rojas.

    Returns:
        Instancia inmutable y validada de `BaseConocimientoTriaje`.

    Raises:
        ErrorConfiguracionTriaje: Si algún archivo falta, tiene YAML corrupto,
            omite campos obligatorios, repite IDs o presenta colisiones léxicas.
    """
    carpeta = Path(config_dir)
    if not carpeta.exists() or not carpeta.is_dir():
        raise ErrorConfiguracionTriaje(f"El directorio de configuración no existe: {carpeta}")

    banderas_doc: BanderasRojasArchivo = _validar_modelo(
        BanderasRojasArchivo,
        _leer_yaml(carpeta / "banderas_rojas.yaml"),
        "banderas_rojas.yaml",
    )
    if len(banderas_doc.banderas_rojas) < min_banderas_produccion:
        raise ErrorConfiguracionTriaje(
            f"Error en 'banderas_rojas.yaml': se requieren al menos "
            f"{min_banderas_produccion} banderas rojas y solo se encontraron "
            f"{len(banderas_doc.banderas_rojas)}."
        )

    sintomas_doc: SintomasArchivo = _validar_modelo(
        SintomasArchivo,
        _leer_yaml(carpeta / "sintomas.yaml"),
        "sintomas.yaml",
    )
    partes_doc: PartesCuerpoArchivo = _validar_modelo(
        PartesCuerpoArchivo,
        _leer_yaml(carpeta / "partes_cuerpo.yaml"),
        "partes_cuerpo.yaml",
    )
    modificadores_doc: ModificadoresArchivo = _validar_modelo(
        ModificadoresArchivo,
        _leer_yaml(carpeta / "modificadores.yaml"),
        "modificadores.yaml",
    )
    config_doc: ConfigGeneralArchivo = _validar_modelo(
        ConfigGeneralArchivo,
        _leer_yaml(carpeta / "config.yaml"),
        "config.yaml",
    )
    mensajes_doc: MensajesArchivo = _validar_modelo(
        MensajesArchivo,
        _leer_yaml(carpeta / "mensajes.yaml"),
        "mensajes.yaml",
    )
    preprocesamiento_doc: PreprocesamientoArchivo = _validar_modelo(
        PreprocesamientoArchivo,
        _leer_yaml(carpeta / "preprocesamiento.yaml"),
        "preprocesamiento.yaml",
    )
    ruta_clinica = carpeta / "clinica_vitalcor.yaml"
    clinica_doc: ClinicaVitalCorArchivo | None = (
        _validar_modelo(
            ClinicaVitalCorArchivo,
            _leer_yaml(ruta_clinica),
            "clinica_vitalcor.yaml",
        )
        if ruta_clinica.is_file()
        else None
    )

    try:
        return BaseConocimientoTriaje(
            banderas_rojas_doc=banderas_doc,
            sintomas_doc=sintomas_doc,
            partes_cuerpo_doc=partes_doc,
            modificadores_doc=modificadores_doc,
            config_doc=config_doc,
            mensajes_doc=mensajes_doc,
            preprocesamiento_doc=preprocesamiento_doc,
            clinica_doc=clinica_doc,
        )
    except ValidationError as exc:
        raise ErrorConfiguracionTriaje(
            _formatear_error_pydantic("validación cruzada /config", exc)
        ) from exc
