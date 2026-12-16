"""Motor determinista de priorización de riesgo con reglas auditables."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from triaje.asercion import EstadoAsercion
from triaje.config_loader import (
    DEFAULT_CONFIG_DIR,
    BaseConocimientoTriaje,
    cargar_base_conocimiento,
)
from triaje.extraccion import EntidadClinica, MencionExtraida
from triaje.preprocesamiento import quitar_tildes

_UMBRAL_CONFIANZA_ALTA = 0.85
_ESTADOS_ACTIVOS = {
    EstadoAsercion.PRESENTE,
    EstadoAsercion.OTRA_PERSONA,
}
_ESTADOS_NO_ACTUALES = {
    EstadoAsercion.NEGADO,
    EstadoAsercion.PASADO,
    EstadoAsercion.HIPOTETICO,
}
_ORDEN_NIVELES = {
    "LEVE": 0,
    "MODERADO": 1,
    "URGENTE": 2,
    "EMERGENCIA": 3,
}


class NivelRiesgo(StrEnum):
    """Niveles ordenados de priorización del caso."""

    EMERGENCIA = "EMERGENCIA"
    URGENTE = "URGENTE"
    MODERADO = "MODERADO"
    LEVE = "LEVE"


class BanderaRiesgo(BaseModel):
    """Bandera roja reconocida y su estado de aserción en este turno."""

    model_config = ConfigDict(frozen=True)

    concepto: str
    nombre: str
    texto_original: str
    asercion: EstadoAsercion
    confianza: float = Field(ge=0.0, le=1.0)
    sujeto: str
    estado: Literal["ACTIVA", "PENDIENTE_CONFIRMACION", "NEGADA", "PASADA", "HIPOTETICA"]
    requiere_confirmacion: bool = False


class TrazaRiesgo(BaseModel):
    """Registro de una regla aplicada o descartada por el motor."""

    model_config = ConfigDict(frozen=True)

    regla: str
    decision: str
    evidencia: str
    justificacion: str


class ResultadoRiesgo(BaseModel):
    """Resultado JSON del motor de riesgo."""

    model_config = ConfigDict(frozen=True)

    nivel: NivelRiesgo
    motivo: str
    banderas: list[BanderaRiesgo]
    puntaje: float = Field(ge=0.0)
    traza: list[TrazaRiesgo]
    requiere_confirmacion: bool


def _normalizar(texto: str) -> str:
    return quitar_tildes(texto.casefold())


def _mismo_sujeto(sujeto_a: str, sujeto_b: str) -> bool:
    return _normalizar(sujeto_a.strip()) == _normalizar(sujeto_b.strip())


def _factor_asercion(asercion: EstadoAsercion) -> float:
    if asercion in _ESTADOS_ACTIVOS:
        return 1.0
    if asercion == EstadoAsercion.INCIERTO:
        return 0.75
    if asercion == EstadoAsercion.PASADO:
        return 0.20
    return 0.0


def _respuesta_niega_claramente(respuesta: object) -> bool:
    if respuesta is False or respuesta == EstadoAsercion.NEGADO:
        return True
    if not isinstance(respuesta, str):
        return False
    return _normalizar(respuesta.strip()) in {
        "no",
        "no es asi",
        "no tengo",
        "no siento",
        "no presenta",
        "negado",
        "negada",
        "nunca",
        "ninguno",
        "ninguna",
        "falso",
        "falsa",
    }


def _nivel_maximo(actual: NivelRiesgo, minimo: NivelRiesgo) -> NivelRiesgo:
    return minimo if _ORDEN_NIVELES[minimo.value] > _ORDEN_NIVELES[actual.value] else actual


def _edad_en_meses(entidad: EntidadClinica) -> float | None:
    if not isinstance(entidad.valor_normalizado, float | int):
        return None
    cantidad = float(entidad.valor_normalizado)
    unidad = _normalizar(entidad.unidad or "")
    if unidad.startswith("mes"):
        return cantidad
    if unidad.startswith("semana"):
        return cantidad / 4.345
    if unidad.startswith("ano") or unidad.startswith("año"):
        return cantidad * 12
    return None


def _es_actual(asercion: EstadoAsercion | None) -> bool:
    return asercion in _ESTADOS_ACTIVOS or asercion == EstadoAsercion.INCIERTO


def _entidad_activa(entidad: EntidadClinica) -> bool:
    return entidad.asercion not in _ESTADOS_NO_ACTUALES


def evaluar_riesgo(
    menciones: Sequence[MencionExtraida],
    entidades: Sequence[EntidadClinica] = (),
    ambiguedades: Sequence[object] = (),
    *,
    base: BaseConocimientoTriaje | None = None,
    config_dir: str = str(DEFAULT_CONFIG_DIR),
    respuestas_confirmacion: Mapping[str, object] | None = None,
    riesgo_previo: ResultadoRiesgo | None = None,
) -> ResultadoRiesgo:
    """Evalúa un turno y conserva los estados previos de emergencia salvo negación explícita.

    `respuestas_confirmacion` se indexa por ID de bandera roja. Una respuesta
    afirmativa o ambigua a una bandera pendiente se trata como no negación y
    escala a EMERGENCIA.
    """
    conocimiento = base or cargar_base_conocimiento(config_dir)
    menciones = tuple(menciones)
    entidades = tuple(entidades)
    ambiguedades = tuple(ambiguedades)
    confirmaciones = respuestas_confirmacion or {}
    banderas_config = {bandera.id: bandera for bandera in conocimiento.banderas_rojas}
    sintomas_config = {sintoma.id: sintoma for sintoma in conocimiento.sintomas}
    menciones_desde_ambiguedad: list[MencionExtraida] = []
    for ambiguedad in ambiguedades:
        if getattr(ambiguedad, "tipo", None) != "bandera_roja_probable":
            continue
        concepto = getattr(ambiguedad, "mention_id", None)
        if concepto not in banderas_config:
            concepto = "BR_01_DOLOR_TORACICO"
        clausula_id = int(getattr(ambiguedad, "clausula_id", 0))
        if any(
            mencion.concepto == concepto and mencion.clausula_id == clausula_id
            for mencion in menciones
        ):
            continue
        confianza = min(max(float(getattr(ambiguedad, "confianza", 0.0) or 0.0), 0.0), 1.0)
        menciones_desde_ambiguedad.append(
            MencionExtraida(
                concepto=concepto,
                nombre_concepto=banderas_config[concepto].nombre,
                texto_original="",
                offset=0,
                start_char=0,
                end_char=0,
                asercion=EstadoAsercion.INCIERTO,
                clausula_id=clausula_id,
                sujeto=str(getattr(ambiguedad, "sujeto", "usuario")),
                confianza=confianza,
                tipo="bandera_roja",
                capa="inferencia",
                nivel_alerta="PROBABLE",
                requiere_confirmacion=True,
                traza=[],
            )
        )
    menciones = (*menciones, *menciones_desde_ambiguedad)
    traza: list[TrazaRiesgo] = []
    banderas: list[BanderaRiesgo] = []
    emergencia_motivos: list[str] = []
    banderas_pendientes: list[MencionExtraida] = []

    for mencion in menciones:
        config = banderas_config.get(mencion.concepto)
        if config is None and mencion.tipo != "bandera_roja":
            continue

        if mencion.asercion == EstadoAsercion.NEGADO:
            estado: Literal[
                "ACTIVA", "PENDIENTE_CONFIRMACION", "NEGADA", "PASADA", "HIPOTETICA"
            ] = "NEGADA"
            justificacion = "La mención está explícitamente negada; no activa riesgo actual."
            regla = "R1_NEGACION_BANDERA"
        elif mencion.asercion == EstadoAsercion.PASADO:
            estado = "PASADA"
            justificacion = "La bandera corresponde al pasado; no se trata como activa."
            regla = "R1_BANDERA_PASADA"
        elif mencion.asercion == EstadoAsercion.HIPOTETICO:
            estado = "HIPOTETICA"
            justificacion = "La mención es hipotética y no describe un evento actual."
            regla = "R1_BANDERA_HIPOTETICA"
        elif mencion.asercion == EstadoAsercion.INCIERTO:
            respuesta_proporcionada = mencion.concepto in confirmaciones
            respuesta = confirmaciones.get(mencion.concepto)
            umbral_alto = max(
                _UMBRAL_CONFIANZA_ALTA,
                conocimiento.config_doc.umbrales.confianza_bandera_roja_default,
            )
            probable = mencion.nivel_alerta == "PROBABLE" or mencion.tipo == "bandera_roja"
            if respuesta_proporcionada and _respuesta_niega_claramente(respuesta):
                estado = "NEGADA"
                justificacion = (
                    "La respuesta de confirmación niega claramente esta bandera concreta."
                )
                regla = "R2_CONFIRMACION_NEGATIVA"
            elif mencion.confianza >= umbral_alto:
                estado = "ACTIVA"
                emergencia_motivos.append(
                    f"{mencion.nombre_concepto} se expresa con incertidumbre pero "
                    f"confianza alta ({mencion.confianza:.2f})"
                )
                justificacion = (
                    "La aserción es incierta, pero la confianza supera el umbral conservador "
                    f"de {umbral_alto:.2f}."
                )
                regla = "R1_INCIERTO_CONFIANZA_ALTA"
            elif respuesta_proporcionada:
                estado = "ACTIVA"
                emergencia_motivos.append(
                    f"la respuesta sobre {mencion.nombre_concepto} no la niega claramente"
                )
                justificacion = (
                    "La respuesta afirmativa o ambigua no descarta la bandera; se escala "
                    "por seguridad."
                )
                regla = "R2_CONFIRMACION_NO_NEGATIVA"
            elif probable:
                estado = "PENDIENTE_CONFIRMACION"
                banderas_pendientes.append(mencion)
                justificacion = (
                    "Bandera probable de baja confianza: se solicita una sola confirmación "
                    "prioritaria antes de escalar."
                )
                regla = "R2_CONFIRMACION_PRIORITARIA"
            else:
                estado = "PENDIENTE_CONFIRMACION"
                banderas_pendientes.append(mencion)
                justificacion = "La bandera es incierta y se conserva pendiente de confirmación."
                regla = "R2_CONFIRMACION_PRIORITARIA"
        else:
            estado = "ACTIVA"
            emergencia_motivos.append(
                f"{mencion.nombre_concepto} está afirmada para {mencion.sujeto}"
            )
            justificacion = "Una bandera roja afirmada activa el cortocircuito de EMERGENCIA."
            regla = "R1_BANDERA_PRESENTE"

        banderas.append(
            BanderaRiesgo(
                concepto=mencion.concepto,
                nombre=mencion.nombre_concepto,
                texto_original=mencion.texto_original,
                asercion=mencion.asercion,
                confianza=mencion.confianza,
                sujeto=mencion.sujeto,
                estado=estado,
                requiere_confirmacion=estado == "PENDIENTE_CONFIRMACION",
            )
        )
        traza.append(
            TrazaRiesgo(
                regla=regla,
                decision=estado,
                evidencia=(
                    f"{mencion.concepto}: «{mencion.texto_original}»; "
                    f"aserción={mencion.asercion.value}; confianza={mencion.confianza:.2f}"
                ),
                justificacion=justificacion,
            )
        )

    # Una pregunta se prioriza sobre otras ambigüedades para no multiplicar aclaraciones.
    bandera_prioritaria = (
        max(banderas_pendientes, key=lambda item: item.confianza) if banderas_pendientes else None
    )
    if bandera_prioritaria is not None:
        for bandera in banderas:
            if (
                bandera.concepto == bandera_prioritaria.concepto
                and bandera.estado == "PENDIENTE_CONFIRMACION"
                and bandera.texto_original == bandera_prioritaria.texto_original
            ):
                index = banderas.index(bandera)
                banderas[index] = bandera.model_copy(update={"requiere_confirmacion": True})
                break

    puntaje_banderas: dict[tuple[str, str], tuple[float, MencionExtraida]] = {}
    for mencion in menciones:
        if mencion.concepto not in banderas_config and mencion.tipo != "bandera_roja":
            continue
        contribucion = mencion.confianza * _factor_asercion(mencion.asercion)
        clave = (mencion.concepto, _normalizar(mencion.sujeto))
        previa = puntaje_banderas.get(clave)
        if previa is None or contribucion > previa[0]:
            puntaje_banderas[clave] = (contribucion, mencion)

    puntaje = sum(contribucion for contribucion, _mencion in puntaje_banderas.values())
    for contribucion, mencion in puntaje_banderas.values():
        if contribucion:
            traza.append(
                TrazaRiesgo(
                    regla="R6_PUNTAJE_BANDERA",
                    decision="sumado",
                    evidencia=(
                        f"{mencion.concepto}; aserción={mencion.asercion.value}; "
                        f"confianza={mencion.confianza:.2f}"
                    ),
                    justificacion=(
                        "La bandera actual contribuye al puntaje, sin sustituir el "
                        "cortocircuito de nivel."
                    ),
                )
            )
    menciones_puntuables: dict[tuple[str, str], tuple[float, MencionExtraida, float]] = {}
    for mencion in menciones:
        if mencion.tipo == "parte_cuerpo" or mencion.concepto in banderas_config:
            continue
        if mencion.asercion in {EstadoAsercion.NEGADO, EstadoAsercion.HIPOTETICO}:
            continue
        if mencion.asercion not in {
            *_ESTADOS_ACTIVOS,
            EstadoAsercion.INCIERTO,
            EstadoAsercion.PASADO,
        }:
            continue
        sintoma = sintomas_config.get(mencion.concepto)
        peso = (
            sintoma.peso_riesgo
            if sintoma
            else 0.25 * mencion.confianza
            if mencion.tipo == "inferencia"
            else 0.0
        )
        contribucion = peso * _factor_asercion(mencion.asercion)
        clave = (mencion.concepto, _normalizar(mencion.sujeto))
        previa = menciones_puntuables.get(clave)
        if previa is None or contribucion > previa[0]:
            menciones_puntuables[clave] = (contribucion, mencion, peso)

    for contribucion, mencion, peso in menciones_puntuables.values():
        puntaje += contribucion
        traza.append(
            TrazaRiesgo(
                regla="R6_PUNTAJE_SINTOMA",
                decision="sumado" if contribucion else "sin_aporte",
                evidencia=(
                    f"{mencion.concepto}; aserción={mencion.asercion.value}; "
                    f"peso={peso:.2f}; factor={_factor_asercion(mencion.asercion):.2f}"
                ),
                justificacion=(
                    "Síntoma no negado incorporado al puntaje; las menciones repetidas del "
                    "mismo concepto y paciente no se cuentan dos veces."
                ),
            )
        )

    puntaje = round(puntaje, 3)
    umbral_moderado = conocimiento.config_doc.umbrales.riesgo_acumulado_alerta_moderada
    nivel = (
        NivelRiesgo.URGENTE
        if puntaje >= 2 * umbral_moderado
        else NivelRiesgo.MODERADO
        if puntaje >= umbral_moderado
        else NivelRiesgo.LEVE
    )
    motivo = (
        f"Se asignó nivel {nivel.value} porque el puntaje acumulado de síntomas "
        f"({puntaje:.2f}) se evaluó con el umbral moderado configurado "
        f"({umbral_moderado:.2f})."
    )

    emergencia_motivos = list(dict.fromkeys(emergencia_motivos))
    if emergencia_motivos:
        nivel = NivelRiesgo.EMERGENCIA
        motivo = "Se activó EMERGENCIA porque " + "; además, ".join(emergencia_motivos) + "."
        traza.append(
            TrazaRiesgo(
                regla="R1_CORTOCIRCUITO_EMERGENCIA",
                decision="EMERGENCIA",
                evidencia="; ".join(emergencia_motivos),
                justificacion=(
                    "La prioridad de una bandera roja actual prevalece sobre el puntaje acumulado."
                ),
            )
        )

    if bandera_prioritaria is not None and nivel != NivelRiesgo.EMERGENCIA:
        nivel = _nivel_maximo(nivel, NivelRiesgo.URGENTE)
        motivo = (
            f"Se asignó nivel {nivel.value} porque {bandera_prioritaria.nombre_concepto} "
            "es una bandera probable de baja confianza y requiere una única pregunta "
            "prioritaria de confirmación."
        )
        traza.append(
            TrazaRiesgo(
                regla="R2_CONFIRMACION_PRIORITARIA",
                decision="URGENTE_CON_CONFIRMACION",
                evidencia=(
                    f"{bandera_prioritaria.concepto}; confianza={bandera_prioritaria.confianza:.2f}"
                ),
                justificacion=(
                    "Se pregunta primero por la señal de mayor confianza; si la respuesta "
                    "no la niega claramente, el siguiente turno escala a EMERGENCIA."
                ),
            )
        )

    fiebre_actual: list[MencionExtraida] = [
        mencion
        for mencion in menciones
        if mencion.concepto == "SINT_01_FIEBRE" and _es_actual(mencion.asercion)
    ]
    temperaturas_altas = [
        entidad
        for entidad in entidades
        if entidad.tipo == "temperatura"
        and isinstance(entidad.valor_normalizado, float | int)
        and float(entidad.valor_normalizado) >= 39.0
        and _entidad_activa(entidad)
    ]
    intensidades_altas = [
        entidad
        for entidad in entidades
        if entidad.tipo == "intensidad"
        and entidad.valor_normalizado == "8-10"
        and entidad.unidad == "/10_estimado"
        and _entidad_activa(entidad)
    ]
    fiebre_alta_por_sujeto: set[str] = set()
    for fiebre in fiebre_actual:
        tiene_temperatura_alta = any(
            _mismo_sujeto(fiebre.sujeto, temperatura.sujeto) for temperatura in temperaturas_altas
        )
        tiene_intensidad_alta = any(
            intensidad.clausula_id == fiebre.clausula_id
            and _mismo_sujeto(fiebre.sujeto, intensidad.sujeto)
            and (
                0 <= intensidad.start_char - fiebre.end_char <= 3
                or 0 <= fiebre.start_char - intensidad.end_char <= 3
            )
            for intensidad in intensidades_altas
        )
        if (
            tiene_temperatura_alta
            or tiene_intensidad_alta
            or fiebre.intensidad
            in {
                "alta",
                "muy_alta",
            }
        ):
            fiebre_alta_por_sujeto.add(fiebre.sujeto)

    torax_actual = [
        mencion
        for mencion in menciones
        if mencion.asercion not in _ESTADOS_NO_ACTUALES
        and (
            mencion.concepto == "BR_01_DOLOR_TORACICO"
            or (
                mencion.tipo in {"inferencia", "sintoma"}
                and any(
                    palabra
                    in _normalizar(
                        f"{mencion.parte_cuerpo or ''} {mencion.nombre_concepto} "
                        f"{mencion.texto_original}"
                    )
                    for palabra in ("torax", "pecho", "corazon", "cardiac")
                )
            )
        )
    ]
    fiebre_torax = [
        (fiebre, torax)
        for sujeto in fiebre_alta_por_sujeto
        for fiebre in fiebre_actual
        if _mismo_sujeto(fiebre.sujeto, sujeto)
        for torax in torax_actual
        if _mismo_sujeto(fiebre.sujeto, torax.sujeto)
    ]
    if fiebre_torax:
        fiebre, torax = fiebre_torax[0]
        pecho_afirmado = torax.asercion in _ESTADOS_ACTIVOS
        nivel = (
            NivelRiesgo.EMERGENCIA if pecho_afirmado else _nivel_maximo(nivel, NivelRiesgo.URGENTE)
        )
        if pecho_afirmado:
            emergencia_motivos.append("la fiebre alta coincide con una molestia torácica afirmada")
        traza.append(
            TrazaRiesgo(
                regla="R4_FIEBRE_ALTA_MAS_TORAX",
                decision="EMERGENCIA" if pecho_afirmado else "URGENTE_MINIMO",
                evidencia=f"{fiebre.concepto} + {torax.concepto}",
                justificacion=(
                    "Fiebre alta junto con molestia torácica/cardíaca exige como mínimo "
                    "atención urgente; una bandera torácica afirmada conserva emergencia."
                ),
            )
        )
        if not emergencia_motivos:
            motivo = (
                f"Se asignó nivel {nivel.value} porque hay fiebre alta y una mención "
                "torácica o cardíaca para el mismo paciente."
            )
        elif pecho_afirmado and len(emergencia_motivos) == 1:
            motivo = (
                "Se activó EMERGENCIA porque la fiebre alta coincide con una molestia "
                "torácica afirmada."
            )

    sintomas_actuales = [
        mencion
        for mencion in menciones
        if mencion.tipo in {"sintoma", "inferencia"}
        and mencion.concepto not in banderas_config
        and _es_actual(mencion.asercion)
    ]
    embarazos_activos = [
        entidad
        for entidad in entidades
        if entidad.tipo == "embarazo"
        and entidad.valor_normalizado is True
        and _entidad_activa(entidad)
    ]
    sangrados_activos = [
        mencion
        for mencion in menciones
        if mencion.asercion not in _ESTADOS_NO_ACTUALES
        and (
            mencion.concepto == "BR_04_SANGRADO_GRAVE"
            or any(
                palabra in _normalizar(f"{mencion.nombre_concepto} {mencion.texto_original}")
                for palabra in ("sangrado", "hemorragia", "sangre")
            )
        )
    ]
    if any(
        _mismo_sujeto(embarazo.sujeto, sangrado.sujeto)
        for embarazo in embarazos_activos
        for sangrado in sangrados_activos
    ):
        nivel = _nivel_maximo(nivel, NivelRiesgo.URGENTE)
        traza.append(
            TrazaRiesgo(
                regla="R5_EMBARAZO_CON_SANGRADO",
                decision="URGENTE_MINIMO",
                evidencia="embarazo afirmado + sangrado actual",
                justificacion=(
                    "La combinación de embarazo y sangrado requiere evaluación urgente."
                ),
            )
        )
        if not emergencia_motivos:
            motivo = (
                f"Se asignó nivel {nivel.value} porque se detectó embarazo con sangrado "
                "actual para la misma persona."
            )

    comorbilidades_activas = [
        entidad
        for entidad in entidades
        if entidad.tipo == "comorbilidad" and _entidad_activa(entidad)
    ]
    cardiopatia = [
        entidad
        for entidad in comorbilidades_activas
        if entidad.valor_normalizado == "enfermedad_cardiaca"
    ]
    adultos_mayores = [
        entidad
        for entidad in entidades
        if entidad.tipo == "edad" and entidad.grupo_etario == "adulto_mayor"
    ]
    if any(
        _mismo_sujeto(edad.sujeto, cardiopatia_item.sujeto)
        and any(_mismo_sujeto(edad.sujeto, sintoma.sujeto) for sintoma in sintomas_actuales)
        for edad in adultos_mayores
        for cardiopatia_item in cardiopatia
    ):
        nivel = _nivel_maximo(nivel, NivelRiesgo.URGENTE)
        traza.append(
            TrazaRiesgo(
                regla="R5_ADULTO_MAYOR_CARDIOPATIA",
                decision="URGENTE_MINIMO",
                evidencia="edad de 60 años o más + cardiopatía + síntoma actual",
                justificacion=(
                    "La edad avanzada y la comorbilidad cardíaca aumentan el riesgo del "
                    "síntoma actual."
                ),
            )
        )
        if not emergencia_motivos:
            motivo = (
                f"Se asignó nivel {nivel.value} porque un adulto mayor con comorbilidad "
                "cardíaca presenta un síntoma actual."
            )

    inmunosupresion = [
        entidad
        for entidad in comorbilidades_activas
        if entidad.valor_normalizado == "inmunosupresion"
    ]
    if any(
        _mismo_sujeto(entidad.sujeto, sintoma.sujeto)
        for entidad in inmunosupresion
        for sintoma in sintomas_actuales
    ):
        nivel = _nivel_maximo(nivel, NivelRiesgo.URGENTE)
        traza.append(
            TrazaRiesgo(
                regla="R5_INMUNOSUPRESION",
                decision="URGENTE_MINIMO",
                evidencia="inmunosupresión + síntoma actual",
                justificacion=(
                    "La inmunosupresión junto con un síntoma activo requiere una prioridad mayor."
                ),
            )
        )
        if not emergencia_motivos:
            motivo = (
                f"Se asignó nivel {nivel.value} porque la persona inmunosuprimida presenta "
                "un síntoma actual."
            )

    fiebres_en_lactantes = [
        (edad, fiebre)
        for edad in entidades
        if edad.tipo == "edad" and edad.grupo_etario == "lactante"
        for fiebre in fiebre_actual
        if _mismo_sujeto(edad.sujeto, fiebre.sujeto)
    ]
    for edad, fiebre in fiebres_en_lactantes:
        meses = _edad_en_meses(edad)
        ya_habia_emergencia = bool(emergencia_motivos)
        if meses is not None and meses < 3:
            nivel = NivelRiesgo.EMERGENCIA
            detalle = "bebé menor de tres meses con fiebre actual"
            emergencia_motivos.append(detalle)
            banderas.append(
                BanderaRiesgo(
                    concepto=fiebre.concepto,
                    nombre="Fiebre en bebé menor de tres meses",
                    texto_original=fiebre.texto_original,
                    asercion=fiebre.asercion,
                    confianza=fiebre.confianza,
                    sujeto=fiebre.sujeto,
                    estado="ACTIVA",
                )
            )
            regla = "R5_FIEBRE_MENOR_TRES_MESES"
            decision = "EMERGENCIA"
        else:
            nivel = _nivel_maximo(nivel, NivelRiesgo.URGENTE)
            detalle = "lactante con fiebre actual y edad exacta no confirmada"
            regla = "R5_FIEBRE_LACTANTE"
            decision = "URGENTE_MINIMO"
        traza.append(
            TrazaRiesgo(
                regla=regla,
                decision=decision,
                evidencia=f"{edad.texto_original} + {fiebre.texto_original}",
                justificacion=(
                    "La fiebre en un bebé requiere priorización conservadora; menores de "
                    "tres meses escalan a emergencia."
                ),
            )
        )
        if not ya_habia_emergencia:
            motivo = (
                f"Se activó EMERGENCIA porque {detalle}."
                if decision == "EMERGENCIA"
                else f"Se asignó nivel {nivel.value} porque {detalle}."
            )

    if bandera_prioritaria is not None and nivel != NivelRiesgo.EMERGENCIA:
        requiere_confirmacion = True
    else:
        requiere_confirmacion = False

    if riesgo_previo and riesgo_previo.nivel == NivelRiesgo.EMERGENCIA:
        anteriores_activas = [
            bandera for bandera in riesgo_previo.banderas if bandera.estado == "ACTIVA"
        ]
        if not anteriores_activas:
            conservar_previo = True
        else:
            ids_negados = {
                (mencion.concepto, _normalizar(mencion.sujeto))
                for mencion in menciones
                if mencion.asercion == EstadoAsercion.NEGADO
            }
            conservar_previo = any(
                (bandera.concepto, _normalizar(bandera.sujeto)) not in ids_negados
                for bandera in anteriores_activas
            )
        if conservar_previo:
            emergencia_actual = nivel == NivelRiesgo.EMERGENCIA
            nivel = NivelRiesgo.EMERGENCIA
            requiere_confirmacion = False
            if not emergencia_actual:
                motivo = (
                    "Se conservó EMERGENCIA porque el riesgo anterior sigue activo y no hay "
                    "una negación explícita de cada bandera que lo activó."
                )
            traza.append(
                TrazaRiesgo(
                    regla="R7_MONOTONICIDAD",
                    decision="EMERGENCIA_CONSERVADA",
                    evidencia="resultado previo EMERGENCIA",
                    justificacion=(
                        "Un turno no reduce una emergencia ya activada sin negar explícitamente "
                        "la bandera correspondiente."
                    ),
                )
            )
        else:
            traza.append(
                TrazaRiesgo(
                    regla="R7_MONOTONICIDAD",
                    decision="DESACTIVADA_POR_NEGACION_EXPLICITA",
                    evidencia="se negaron explícitamente todas las banderas previas activas",
                    justificacion=(
                        "La excepción de monotonicidad se limita a la negación de cada "
                        "bandera que activó la emergencia anterior."
                    ),
                )
            )

    if ambiguedades:
        traza.append(
            TrazaRiesgo(
                regla="R8_AMBIGUEDADES",
                decision="registradas",
                evidencia="; ".join(
                    str(getattr(ambiguedad, "tipo", "ambiguedad")) for ambiguedad in ambiguedades
                ),
                justificacion=(
                    "Las ambigüedades se conservan para auditoría; por sí solas no se "
                    "convierten en síntomas afirmados."
                ),
            )
        )

    if nivel in {NivelRiesgo.MODERADO, NivelRiesgo.URGENTE} and not emergencia_motivos:
        # Los disparadores especiales ya incorporaron su explicación al motivo.
        if not motivo.startswith("Se asignó nivel"):
            motivo = (
                f"Se asignó nivel {nivel.value} porque el puntaje o las reglas especiales "
                "superan la prioridad leve."
            )
    traza.append(
        TrazaRiesgo(
            regla="R6_NIVEL_FINAL",
            decision=nivel.value,
            evidencia=f"puntaje={puntaje:.3f}; confirmacion={requiere_confirmacion}",
            justificacion=motivo,
        )
    )
    return ResultadoRiesgo(
        nivel=nivel,
        motivo=motivo,
        banderas=banderas,
        puntaje=puntaje,
        traza=traza,
        requiere_confirmacion=requiere_confirmacion,
    )
