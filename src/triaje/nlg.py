"""Generación segura de mensajes finales a partir del nivel de riesgo validado."""

from __future__ import annotations

import re
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from triaje.asercion import EstadoAsercion
from triaje.config_loader import (
    DEFAULT_CONFIG_DIR,
    BaseConocimientoTriaje,
    PlantillaNivelConfig,
    cargar_base_conocimiento,
)
from triaje.extraccion import MencionExtraida
from triaje.motor_riesgo import NivelRiesgo, ResultadoRiesgo
from triaje.preprocesamiento import quitar_tildes

_TOKEN_RE = re.compile(r"\b[\wáéíóúüñ]+\b", re.IGNORECASE)
_ASERCIONES_ACTUALES = {
    EstadoAsercion.PRESENTE,
    EstadoAsercion.OTRA_PERSONA,
    EstadoAsercion.INCIERTO,
}
_PALABRAS_DE_ESTILO = {
    "a",
    "al",
    "algo",
    "alguien",
    "aunque",
    "con",
    "como",
    "comprendo",
    "compartirlo",
    "comunicate",
    "cuando",
    "de",
    "del",
    "describes",
    "entiendo",
    "espero",
    "esta",
    "gracias",
    "hoy",
    "importante",
    "la",
    "las",
    "lo",
    "los",
    "me",
    "mi",
    "mientras",
    "mucha",
    "mucho",
    "muy",
    "o",
    "para",
    "por",
    "que",
    "refieres",
    "salud",
    "si",
    "siento",
    "sin",
    "te",
    "tu",
    "un",
    "una",
    "y",
}


class ResultadoNLG(BaseModel):
    """Mensaje final trazable para una sola evaluación del motor."""

    model_config = ConfigDict(frozen=True)

    nivel: NivelRiesgo
    mensaje: str
    resumen: str
    especialidad: str
    reescritura_aplicada: bool
    reescritura_rechazada: bool


def _normalizar(texto: str) -> str:
    return " ".join(quitar_tildes(texto.casefold()).split())


def _tokens(texto: str) -> set[str]:
    return {_normalizar(token) for token in _TOKEN_RE.findall(texto)}


class GeneradorNLG:
    """Renderiza plantillas locales y opcionalmente admite un reescritor local.

    El callback de reescritura solo se ejecuta con `habilitar_reescritura=True`.
    No se conecta a servicios externos: la aplicación debe inyectar un callback
    que use su modelo local.
    """

    def __init__(
        self,
        *,
        base: BaseConocimientoTriaje | None = None,
        config_dir: str | Path = DEFAULT_CONFIG_DIR,
        reescritor: Callable[[str], str] | None = None,
        habilitar_reescritura: bool = False,
    ) -> None:
        if habilitar_reescritura and reescritor is None:
            raise ValueError("Se requiere un reescritor local cuando la opción está habilitada.")
        self._base = base or cargar_base_conocimiento(config_dir)
        self._reescritor = reescritor
        self._habilitar_reescritura = habilitar_reescritura
        self._variantes_usadas: dict[NivelRiesgo, int] = {}
        self._lock = threading.Lock()
        self._ids_sintomas = {sintoma.id for sintoma in self._base.sintomas}
        self._sintomas_por_id = {sintoma.id: sintoma for sintoma in self._base.sintomas}
        self._banderas_por_id = {bandera.id: bandera for bandera in self._base.banderas_rojas}

    def generar(
        self,
        riesgo: ResultadoRiesgo,
        menciones: Sequence[MencionExtraida] = (),
        *,
        variante: int | None = None,
    ) -> ResultadoNLG:
        """Genera texto desde el resultado y las menciones revisadas por el motor."""
        plantilla = self._plantilla(riesgo.nivel)
        resumen = self._resumen(riesgo, menciones)
        especialidad = self._especialidad(riesgo, menciones)
        apertura = self._apertura(riesgo.nivel, plantilla, variante)
        numeros = self._telefonos(riesgo)
        aviso = self._base.mensajes_doc.avisos_legales.recordatorio_alerta
        cuerpo = plantilla.cuerpo.format(
            apertura=apertura,
            resumen=resumen,
            especialidad=especialidad,
            tel_samu=self._base.config_doc.telefonos_emergencia.samu.numero,
            tel_bomberos=self._base.config_doc.telefonos_emergencia.bomberos.numero,
            tel_minsa=self._base.config_doc.telefonos_emergencia.minsa_salud.numero,
            telefonos=numeros,
        )
        cierre = plantilla.cierre.format(
            recordatorio_alerta=aviso,
            tel_samu=self._base.config_doc.telefonos_emergencia.samu.numero,
            tel_bomberos=self._base.config_doc.telefonos_emergencia.bomberos.numero,
            tel_minsa=self._base.config_doc.telefonos_emergencia.minsa_salud.numero,
        )
        mensaje = f"{plantilla.titulo}\n\n{cuerpo}\n\n{cierre}"

        rechazada = False
        aplicada = False
        if self._habilitar_reescritura:
            if self._reescritor is None:
                raise RuntimeError("El reescritor habilitado no está disponible.")
            reescrita = self._reescritor(mensaje)
            if not isinstance(reescrita, str):
                raise TypeError("El reescritor debe devolver un texto.")
            if self._validar_reescritura(
                original=mensaje,
                reescrita=reescrita,
                nivel=riesgo.nivel,
                resumen=resumen,
                especialidad=especialidad,
                aviso=aviso,
                numeros=numeros,
            ):
                mensaje = reescrita.strip()
                aplicada = True
            else:
                rechazada = True

        return ResultadoNLG(
            nivel=riesgo.nivel,
            mensaje=mensaje,
            resumen=resumen,
            especialidad=especialidad,
            reescritura_aplicada=aplicada,
            reescritura_rechazada=rechazada,
        )

    def mensaje_sin_sintomas(
        self,
        situacion: Literal["rechazo", "ausencia", "espera"],
    ) -> str:
        """Responde conversacionalmente sin crear una evaluación clínica."""
        situaciones = self._base.mensajes_doc.situaciones_conversacionales
        plantillas = {
            "rechazo": situaciones.rechazo_contar_sintomas,
            "ausencia": situaciones.ausencia_de_malestar,
            "espera": situaciones.espera_activa_sin_sintomas,
        }
        return plantillas[situacion].format(
            tel_samu=self._base.config_doc.telefonos_emergencia.samu.numero,
        )

    def _plantilla(self, nivel: NivelRiesgo) -> PlantillaNivelConfig:
        clave = nivel.value
        if clave not in self._base.mensajes_doc.plantillas_nivel:
            raise ValueError(f"No existe una plantilla NLG para el nivel {clave}.")
        return self._base.mensajes_doc.plantillas_nivel[clave]

    def _apertura(
        self,
        nivel: NivelRiesgo,
        plantilla: PlantillaNivelConfig,
        variante: int | None,
    ) -> str:
        if not plantilla.aperturas:
            return "Por lo que describes"
        if variante is None:
            with self._lock:
                indice = self._variantes_usadas.get(nivel, 0)
                self._variantes_usadas[nivel] = indice + 1
        else:
            indice = variante
        return plantilla.aperturas[indice % len(plantilla.aperturas)]

    def _conceptos_validados(self, riesgo: ResultadoRiesgo) -> set[str]:
        validados = {
            bandera.concepto
            for bandera in riesgo.banderas
            if bandera.estado in {"ACTIVA", "PENDIENTE_CONFIRMACION"}
            and bandera.concepto in self._banderas_por_id
        }
        for item in riesgo.traza:
            if item.regla != "R6_PUNTAJE_SINTOMA":
                continue
            concepto = item.evidencia.split(";", maxsplit=1)[0].strip()
            if concepto in self._ids_sintomas:
                validados.add(concepto)
        return validados

    def _resumen(
        self,
        riesgo: ResultadoRiesgo,
        menciones: Sequence[MencionExtraida],
    ) -> str:
        validados = self._conceptos_validados(riesgo)
        etiquetas: dict[tuple[str, str], str] = {}
        banderas_relevantes = {
            (bandera.concepto, _normalizar(bandera.sujeto)): bandera
            for bandera in riesgo.banderas
            if bandera.estado in {"ACTIVA", "PENDIENTE_CONFIRMACION"}
            and bandera.concepto in self._banderas_por_id
        }
        inciertas: set[tuple[str, str]] = set()

        for mencion in menciones:
            if mencion.asercion not in _ASERCIONES_ACTUALES or mencion.concepto not in validados:
                continue
            if mencion.concepto in self._sintomas_por_id:
                nombre = self._sintomas_por_id[mencion.concepto].nombre
            elif (mencion.concepto, _normalizar(mencion.sujeto)) in banderas_relevantes:
                nombre = self._banderas_por_id[mencion.concepto].nombre
            else:
                continue
            sujeto = _normalizar(mencion.sujeto)
            bandera = banderas_relevantes.get((mencion.concepto, sujeto))
            if (
                self._requiere_lenguaje_incierto(mencion.confianza)
                or (mencion.asercion == EstadoAsercion.INCIERTO)
                or (bandera is not None and bandera.estado == "PENDIENTE_CONFIRMACION")
            ):
                inciertas.add((mencion.concepto, sujeto))
            if sujeto and sujeto != "usuario":
                nombre = f"{nombre} en otra persona"
            clave = (mencion.concepto, sujeto)
            etiquetas[clave] = nombre.casefold()

        for clave, bandera in banderas_relevantes.items():
            if clave not in etiquetas:
                nombre = bandera.nombre
                if clave[1] != "usuario":
                    nombre = f"{nombre} en otra persona"
                etiquetas[clave] = nombre.casefold()
            if bandera.estado == "PENDIENTE_CONFIRMACION" or self._requiere_lenguaje_incierto(
                bandera.confianza
            ):
                inciertas.add(clave)

        if not etiquetas:
            return "no se ha confirmado ninguna molestia actual"
        definitivas = [nombre for clave, nombre in etiquetas.items() if clave not in inciertas]
        posibles = [nombre for clave, nombre in etiquetas.items() if clave in inciertas]
        if definitivas:
            resumen = f"se reconocen estas molestias: {', '.join(definitivas[:3])}"
            if len(definitivas) > 3:
                resumen += " y otros síntomas confirmados"
            if posibles:
                resumen += f"; no puedo confirmar {', '.join(posibles[:3])}"
                if len(posibles) > 3:
                    resumen += " y otras molestias"
            return resumen
        return f"podría tratarse de {', '.join(posibles[:3])}"

    def _requiere_lenguaje_incierto(self, confianza: float) -> bool:
        umbral = max(
            0.85,
            self._base.config_doc.umbrales.confianza_bandera_roja_default,
        )
        return confianza < umbral

    def _especialidad(
        self,
        riesgo: ResultadoRiesgo,
        menciones: Sequence[MencionExtraida],
    ) -> str:
        validados = self._conceptos_validados(riesgo)
        for mencion in menciones:
            sintoma = self._sintomas_por_id.get(mencion.concepto)
            if (
                sintoma is not None
                and mencion.concepto in validados
                and mencion.asercion in _ASERCIONES_ACTUALES
                and mencion.asercion != EstadoAsercion.INCIERTO
                and not self._requiere_lenguaje_incierto(mencion.confianza)
            ):
                return sintoma.especialidad_sugerida
        return "Medicina General"

    def _telefonos(self, riesgo: ResultadoRiesgo) -> str:
        config = self._base.config_doc.telefonos_emergencia
        if riesgo.nivel == NivelRiesgo.EMERGENCIA:
            numeros = f"{config.samu.numero} (SAMU) y {config.bomberos.numero} (Bomberos)"
            if any(
                bandera.concepto == "BR_11_CRISIS_SALUD_MENTAL" and bandera.estado == "ACTIVA"
                for bandera in riesgo.banderas
            ):
                return f"{config.minsa_salud.numero} (Línea 113 Salud MINSA, opción 5), {numeros}"
            return numeros
        return f"{config.samu.numero} (SAMU)"

    def _validar_reescritura(
        self,
        *,
        original: str,
        reescrita: str,
        nivel: NivelRiesgo,
        resumen: str,
        especialidad: str,
        aviso: str,
        numeros: str,
    ) -> bool:
        if not reescrita.strip():
            return False
        texto_normalizado = _normalizar(reescrita)
        obligatorios = [nivel.value, resumen, aviso]
        if nivel != NivelRiesgo.EMERGENCIA:
            obligatorios.append(especialidad)
        if any(_normalizar(texto) not in texto_normalizado for texto in obligatorios):
            return False
        if any(numero not in reescrita for numero in re.findall(r"\d+", numeros)):
            return False
        if nivel == NivelRiesgo.EMERGENCIA and ("?" in reescrita or "¿" in reescrita):
            return False

        vocabulario_adicional = _tokens(reescrita) - _tokens(original)
        return vocabulario_adicional <= _PALABRAS_DE_ESTILO


def generar_mensaje_final(
    riesgo: ResultadoRiesgo,
    menciones: Sequence[MencionExtraida] = (),
    *,
    base: BaseConocimientoTriaje | None = None,
    config_dir: str | Path = DEFAULT_CONFIG_DIR,
    variante: int | None = None,
) -> ResultadoNLG:
    """Función de conveniencia para generar un único mensaje con plantillas locales."""
    generador = GeneradorNLG(base=base, config_dir=config_dir)
    return generador.generar(riesgo, menciones, variante=variante)
