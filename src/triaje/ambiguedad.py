"""Resolución conservadora de ambigüedades y preservación de posibles banderas rojas."""

from __future__ import annotations

import re
from typing import Literal

from triaje.asercion import EstadoAsercion
from triaje.clausulas import Clausula
from triaje.extraccion import MencionExtraida, ResultadoExtraccion, TrazaDecision
from triaje.preprocesamiento import quitar_tildes


class AmbiguedadClinica(TrazaDecision):
    """Pendiente conversacional o inferencia clínica que requiere confirmación."""

    tipo: Literal[
        "sintoma_sin_localizacion",
        "bandera_roja_probable",
        "sintoma_inferido",
        "mencion_incompleta",
    ]
    clausula_id: int
    pregunta: str
    requiere_confirmacion: bool = True
    mention_id: str | None = None


_DESCRIPTORES_SIN_VERBO = (
    "dolor",
    "molestia",
    "adentro",
    "interna",
    "interno",
    "opresión",
    "opresion",
    "punzada",
    "punzante",
    "ardor",
    "peso",
    "aprieta",
    "apretaran",
    "late fuerte",
)


def _contiene(texto: str, expresiones: tuple[str, ...]) -> bool:
    normalizado = quitar_tildes(texto.casefold())
    return any(
        re.search(rf"(?<!\w){re.escape(quitar_tildes(expresion))}(?!\w)", normalizado)
        for expresion in expresiones
    )


def _anadir_bandera(
    resultado: ResultadoExtraccion,
    clausula: Clausula,
    *,
    confianza: float,
    texto_mencion: str,
    start: int,
    end: int,
    parte_cuerpo: str,
    justificacion: str,
) -> MencionExtraida:
    existente = next(
        (
            mencion
            for mencion in resultado.menciones
            if mencion.concepto == "BR_01_DOLOR_TORACICO"
            and mencion.clausula_id == clausula.id
            and mencion.asercion not in {EstadoAsercion.NEGADO, EstadoAsercion.PASADO}
        ),
        None,
    )
    if existente:
        if confianza <= existente.confianza:
            return existente
        return existente.model_copy(
            update={
                "texto_original": texto_mencion,
                "offset": start,
                "start_char": start,
                "end_char": end,
                "asercion": (
                    EstadoAsercion.PRESENTE if confianza >= 0.8 else EstadoAsercion.INCIERTO
                ),
                "confianza": confianza,
                "parte_cuerpo": parte_cuerpo,
                "nivel_alerta": "PROBABLE",
                "requiere_confirmacion": True,
                "vinculado_a": parte_cuerpo,
                "relacion": "bandera_roja_inferida",
                "traza": [
                    *existente.traza,
                    TrazaDecision(
                        capa="resolucion_ambiguedad",
                        resultado="BR_01_DOLOR_TORACICO_PROBABLE",
                        confianza=confianza,
                        justificacion=justificacion,
                    ),
                ],
            }
        )
    return MencionExtraida(
        concepto="BR_01_DOLOR_TORACICO",
        nombre_concepto="Posible molestia torácica o cardíaca",
        texto_original=texto_mencion,
        offset=start,
        start_char=start,
        end_char=end,
        asercion=EstadoAsercion.PRESENTE if confianza >= 0.8 else EstadoAsercion.INCIERTO,
        clausula_id=clausula.id,
        sujeto="usuario",
        confianza=confianza,
        tipo="bandera_roja",
        capa="inferencia",
        parte_cuerpo=parte_cuerpo,
        nivel_alerta="PROBABLE",
        requiere_confirmacion=True,
        vinculado_a=parte_cuerpo,
        relacion="bandera_roja_inferida",
        traza=[
            TrazaDecision(
                capa="resolucion_ambiguedad",
                resultado="BR_01_DOLOR_TORACICO_PROBABLE",
                confianza=confianza,
                justificacion=justificacion,
            )
        ],
    )


def _insertar_o_mejorar_bandera(
    menciones: list[MencionExtraida],
    bandera: MencionExtraida,
) -> None:
    for indice, existente in enumerate(menciones):
        if (
            existente.concepto == bandera.concepto
            and existente.clausula_id == bandera.clausula_id
            and existente.asercion not in {EstadoAsercion.NEGADO, EstadoAsercion.PASADO}
        ):
            if bandera.confianza > existente.confianza:
                menciones[indice] = bandera
            return
    menciones.append(bandera)


def resolver_ambiguedades(resultado: ResultadoExtraccion) -> ResultadoExtraccion:
    """Completa inferencias y pendientes de aclaración sin descartar señales rojas."""
    menciones = list(resultado.menciones)
    ambiguedades: list[AmbiguedadClinica] = []
    cuerpo_por_clausula = {
        mencion.clausula_id: mencion
        for mencion in menciones
        if mencion.tipo == "parte_cuerpo" and mencion.parte_cuerpo
    }

    for clausula in _clausulas(resultado):
        fragmento = resultado.texto_original[clausula.start_char : clausula.end_char]
        normalizado = quitar_tildes(fragmento.casefold())
        parte = cuerpo_por_clausula.get(clausula.id)
        es_comorbilidad_cardiaca = _contiene(
            fragmento,
            (
                "enfermedad cardiaca",
                "problemas del corazon",
                "cardiopatia",
                "miocardiopatia",
            ),
        )
        es_corazon = (
            bool(re.search(r"\b(?:corazon|cardiaco|cardiaca)\b", normalizado))
            and not es_comorbilidad_cardiaca
        )
        descriptor = _contiene(fragmento, _DESCRIPTORES_SIN_VERBO) or any(
            mencion.clausula_id == clausula.id
            and mencion.relacion == "predicado_heredado"
            and mencion.parte_cuerpo == "corazon"
            for mencion in menciones
        )
        hay_verbo = bool(
            re.search(
                r"\b(?:tengo|tiene|duele|duelen|siento|siente|late|molesta|aprieta)\b", normalizado
            )
        )

        if es_corazon and not hay_verbo and descriptor:
            start = parte.start_char if parte else clausula.start_char
            end = parte.end_char if parte else clausula.end_char
            inferida = MencionExtraida(
                concepto="DOLOR_CARDIACO_INFERIDO",
                nombre_concepto="Molestia cardíaca inferida",
                texto_original=resultado.texto_original[start:end],
                offset=start,
                start_char=start,
                end_char=end,
                asercion=EstadoAsercion.PRESENTE,
                clausula_id=clausula.id,
                sujeto="usuario",
                confianza=0.84,
                tipo="inferencia",
                capa="inferencia",
                parte_cuerpo="corazon",
                nivel_alerta="PROBABLE",
                requiere_confirmacion=True,
                vinculado_a="corazon",
                relacion="parte_y_descriptor_sin_verbo",
                traza=[
                    TrazaDecision(
                        capa="resolucion_ambiguedad",
                        resultado="sintoma_cardiaco_inferido",
                        confianza=0.84,
                        justificacion=(
                            "Corazón y descriptor de dolor coinciden sin verbo explícito."
                        ),
                    )
                ],
            )
            if not any(
                m.concepto == inferida.concepto and m.clausula_id == clausula.id for m in menciones
            ):
                menciones.append(inferida)
            ambiguedades.append(
                AmbiguedadClinica(
                    capa="resolucion_ambiguedad",
                    resultado="inferido",
                    confianza=0.84,
                    justificacion="El sitio cardíaco más un descriptor sugiere síntoma, sin verbo.",
                    tipo="sintoma_inferido",
                    clausula_id=clausula.id,
                    pregunta="¿Qué sensación tiene exactamente en el corazón y desde cuándo?",
                    mention_id=inferida.concepto,
                )
            )

        if es_corazon and not descriptor and not hay_verbo:
            start = parte.start_char if parte else clausula.start_char
            end = parte.end_char if parte else clausula.end_char
            bandera = _anadir_bandera(
                resultado,
                clausula,
                confianza=0.42,
                texto_mencion=resultado.texto_original[start:end],
                start=start,
                end=end,
                parte_cuerpo="corazon",
                justificacion=(
                    "Mención aislada de corazón: se conserva como posible bandera roja "
                    "de baja confianza."
                ),
            )
            _insertar_o_mejorar_bandera(menciones, bandera)
            ambiguedades.append(
                AmbiguedadClinica(
                    capa="resolucion_ambiguedad",
                    resultado="bandera_roja_probable",
                    confianza=0.42,
                    justificacion="La palabra corazón aislada es ambigua, pero no se descarta.",
                    tipo="bandera_roja_probable",
                    clausula_id=clausula.id,
                    pregunta="¿Tiene dolor, presión o palpitaciones en el pecho o corazón?",
                    mention_id=bandera.concepto,
                )
            )

        if es_corazon and descriptor:
            start = parte.start_char if parte else clausula.start_char
            end = parte.end_char if parte else clausula.end_char
            bandera = _anadir_bandera(
                resultado,
                clausula,
                confianza=0.86,
                texto_mencion=resultado.texto_original[start:end],
                start=start,
                end=end,
                parte_cuerpo="corazon",
                justificacion=(
                    "Síntoma cardíaco inferido con descriptor local, sujeto a confirmación."
                ),
            )
            _insertar_o_mejorar_bandera(menciones, bandera)

        if parte and not es_corazon and descriptor and not hay_verbo:
            inferida = MencionExtraida(
                concepto=f"SINTOMA_INFERIDO_{(parte.parte_cuerpo or 'GENERAL').upper()}",
                nombre_concepto=f"Síntoma inferido en {parte.nombre_concepto.casefold()}",
                texto_original=parte.texto_original,
                offset=parte.offset,
                start_char=parte.start_char,
                end_char=parte.end_char,
                asercion=EstadoAsercion.PRESENTE,
                clausula_id=clausula.id,
                sujeto=parte.sujeto,
                confianza=0.76,
                tipo="inferencia",
                capa="inferencia",
                parte_cuerpo=parte.parte_cuerpo,
                requiere_confirmacion=True,
                vinculado_a=parte.parte_cuerpo,
                relacion="parte_y_descriptor_sin_verbo",
                traza=[
                    TrazaDecision(
                        capa="resolucion_ambiguedad",
                        resultado="sintoma_inferido",
                        confianza=0.76,
                        justificacion=(
                            "Parte anatómica y descriptor clínico en la cláusula, "
                            "sin verbo explícito."
                        ),
                    )
                ],
            )
            if not any(
                m.concepto == inferida.concepto and m.clausula_id == clausula.id for m in menciones
            ):
                menciones.append(inferida)
            ambiguedades.append(
                AmbiguedadClinica(
                    capa="resolucion_ambiguedad",
                    resultado="inferido",
                    confianza=0.76,
                    justificacion=(
                        "Se infiere síntoma por proximidad entre parte corporal y descriptor."
                    ),
                    tipo="sintoma_inferido",
                    clausula_id=clausula.id,
                    pregunta=(f"¿Qué siente exactamente en {parte.nombre_concepto.casefold()}?"),
                    mention_id=inferida.concepto,
                )
            )
            if parte.parte_cuerpo == "torax_pecho":
                bandera = _anadir_bandera(
                    resultado,
                    clausula,
                    confianza=0.82,
                    texto_mencion=parte.texto_original,
                    start=parte.start_char,
                    end=parte.end_char,
                    parte_cuerpo="torax_pecho",
                    justificacion=(
                        "Descriptor torácico sin verbo explícito: se conserva como posible "
                        "bandera roja para confirmar."
                    ),
                )
                if not any(
                    m.concepto == bandera.concepto and m.clausula_id == clausula.id
                    for m in menciones
                ):
                    menciones.append(bandera)

        if re.fullmatch(r"\s*(?:me\s+)?duele\s*", normalizado):
            ambiguedades.append(
                AmbiguedadClinica(
                    capa="resolucion_ambiguedad",
                    resultado="pendiente",
                    confianza=0.99,
                    justificacion="Hay predicado de dolor pero falta la localización anatómica.",
                    tipo="sintoma_sin_localizacion",
                    clausula_id=clausula.id,
                    pregunta="¿En qué parte del cuerpo siente el dolor?",
                )
            )
        elif _contiene(fragmento, ("me duele", "duele")) and not any(
            mencion.clausula_id == clausula.id
            and mencion.tipo in {"sintoma", "bandera_roja", "inferencia"}
            for mencion in menciones
        ):
            ambiguedades.append(
                AmbiguedadClinica(
                    capa="resolucion_ambiguedad",
                    resultado="pendiente",
                    confianza=0.80,
                    justificacion=(
                        "Predicado clínico sin concepto reconocido; se requiere aclaración."
                    ),
                    tipo="mencion_incompleta",
                    clausula_id=clausula.id,
                    pregunta="¿Qué síntoma siente y en qué parte del cuerpo?",
                )
            )

    # La frase con "sino adentro" enlaza el hallazgo interno al corazón citado
    # antes y eleva la confianza por evidencia contextual concordante.
    menciones_corazon = [
        mencion
        for mencion in menciones
        if mencion.parte_cuerpo == "corazon"
        and mencion.asercion
        not in {EstadoAsercion.NEGADO, EstadoAsercion.PASADO, EstadoAsercion.HIPOTETICO}
    ]
    tiene_corazon = bool(menciones_corazon)
    pecho_exterior_negado = any(
        mencion.parte_cuerpo == "torax_pecho" and mencion.asercion == EstadoAsercion.NEGADO
        for mencion in menciones
    )
    clausula_interior = next(
        (
            c
            for c in resultado.clausulas
            if (
                c.conector_previo in {"sino", "sino que"}
                or (tiene_corazon and pecho_exterior_negado)
            )
            and _contiene(c.texto, ("adentro", "internamente"))
        ),
        None,
    )
    if tiene_corazon and clausula_interior:
        inicio_interno = re.search(r"\b(?:adentro|internamente)\b", clausula_interior.texto, re.I)
        if inicio_interno:
            start = clausula_interior.start_char + inicio_interno.start()
            end = clausula_interior.start_char + inicio_interno.end()
            if not any(
                mencion.concepto == "DOLOR_INTERNO" and mencion.clausula_id == clausula_interior.id
                for mencion in menciones
            ):
                menciones.append(
                    MencionExtraida(
                        concepto="DOLOR_INTERNO",
                        nombre_concepto="Dolor interno",
                        texto_original=resultado.texto_original[start:end],
                        offset=start,
                        start_char=start,
                        end_char=end,
                        asercion=EstadoAsercion.PRESENTE,
                        clausula_id=clausula_interior.id,
                        sujeto=menciones_corazon[-1].sujeto,
                        confianza=0.90,
                        tipo="inferencia",
                        capa="inferencia",
                        parte_cuerpo="corazon",
                        nivel_alerta="PROBABLE",
                        requiere_confirmacion=True,
                        vinculado_a="corazon",
                        relacion="correccion_sino",
                        traza=[
                            TrazaDecision(
                                capa="resolucion_ambiguedad",
                                resultado="dolor_interno_vinculado_corazon",
                                confianza=0.90,
                                justificacion=(
                                    "Molestia interna vinculada a corazón y a la negación "
                                    "explícita del pecho exterior."
                                ),
                            )
                        ],
                    )
                )
        relacionado = next(
            (
                menc
                for menc in menciones
                if menc.clausula_id == clausula_interior.id and menc.relacion == "correccion_sino"
            ),
            None,
        )
        if relacionado or pecho_exterior_negado:
            evidencia = relacionado or next(
                mencion
                for mencion in menciones
                if mencion.concepto == "DOLOR_INTERNO"
                and mencion.clausula_id == clausula_interior.id
            )
            bandera = _anadir_bandera(
                resultado,
                clausula_interior,
                confianza=0.90,
                texto_mencion=evidencia.texto_original,
                start=evidencia.start_char,
                end=evidencia.end_char,
                parte_cuerpo="corazon",
                justificacion=(
                    "La corrección con «sino adentro» reubica la molestia negada "
                    "en el pecho exterior hacia el corazón previamente mencionado."
                ),
            )
            _insertar_o_mejorar_bandera(menciones, bandera)
            ambiguedades.append(
                AmbiguedadClinica(
                    capa="resolucion_ambiguedad",
                    resultado="bandera_roja_probable",
                    confianza=0.90,
                    justificacion=(
                        "El síntoma fue ubicado internamente en el corazón mediante "
                        "la corrección con «sino»; se conserva como bandera roja."
                    ),
                    tipo="bandera_roja_probable",
                    clausula_id=clausula_interior.id,
                    pregunta=(
                        "¿Confirma que la molestia es dentro del corazón/pecho y continúa ahora?"
                    ),
                    mention_id=bandera.concepto,
                )
            )

    return resultado.model_copy(
        update={
            "menciones": sorted(
                menciones,
                key=lambda m: (m.start_char, m.end_char, m.concepto),
            ),
            "ambiguedades": ambiguedades,
        }
    )


def _clausulas(resultado: ResultadoExtraccion) -> list[Clausula]:
    return resultado.clausulas


__all__ = ["AmbiguedadClinica", "resolver_ambiguedades"]
