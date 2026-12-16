"""Pruebas de conversaciones, transiciones y privacidad del gestor."""

from __future__ import annotations

import pytest

from triaje.asercion import EstadoAsercion
from triaje.config_loader import cargar_base_conocimiento
from triaje.gestor_dialogo import EstadoDialogo, GestorDialogo
from triaje.motor_riesgo import NivelRiesgo


def _gestor(**kwargs: object) -> GestorDialogo:
    return GestorDialogo(usar_semantica=False, **kwargs)


def test_inicio_pregunta_por_sintomas_y_no_guarda_el_texto() -> None:
    gestor = _gestor()
    inicio = gestor.iniciar_conversacion()

    assert inicio.estado == EstadoDialogo.RECOLECCION
    assert inicio.requiere_respuesta
    assert inicio.respuesta.count("?") == 1
    assert inicio.turnos == 0

    respuesta = gestor.procesar_turno("me duele la cabeza desde ayer", inicio.sesion_id)
    estado = gestor.obtener_estado(inicio.sesion_id)

    assert estado is not None
    assert respuesta.estado == EstadoDialogo.RECOLECCION
    assert all(not mencion.texto_original for mencion in estado.menciones)
    assert all(not entidad.texto_original for entidad in estado.entidades)
    assert "me duele la cabeza" not in repr(estado)
    assert "desde ayer" not in repr(estado)


def test_bandera_roja_directa_finaliza_y_no_vuelve_a_preguntar() -> None:
    gestor = _gestor()
    emergencia = gestor.procesar_turno("me duele el pecho")

    assert emergencia.estado == EstadoDialogo.EMERGENCIA_FINALIZADA
    assert emergencia.riesgo.nivel == NivelRiesgo.EMERGENCIA
    assert "Se activó EMERGENCIA porque" in emergencia.riesgo.motivo
    assert not emergencia.requiere_respuesta
    assert "no puedo descartar un problema" in emergencia.respuesta.casefold()
    assert "106" in emergencia.respuesta
    assert "116" in emergencia.respuesta
    assert "?" not in emergencia.respuesta

    repetida = gestor.procesar_turno("no", emergencia.sesion_id)
    assert repetida.estado == EstadoDialogo.EMERGENCIA_FINALIZADA
    assert not repetida.requiere_respuesta
    assert repetida.turnos == emergencia.turnos


def test_bandera_roja_que_aparece_en_el_tercer_turno_escala_de_inmediato() -> None:
    gestor = _gestor()
    respuesta = gestor.procesar_turno("tengo tos")
    respuesta = gestor.procesar_turno("desde ayer", respuesta.sesion_id)
    respuesta = gestor.procesar_turno("me duele el pecho", respuesta.sesion_id)

    assert respuesta.turnos == 3
    assert respuesta.estado == EstadoDialogo.EMERGENCIA_FINALIZADA
    assert respuesta.riesgo.nivel == NivelRiesgo.EMERGENCIA
    assert not respuesta.requiere_respuesta


def test_dialogo_leve_acepta_respuestas_cortas_y_finaliza() -> None:
    gestor = _gestor()
    respuesta = gestor.procesar_turno("tengo tos")
    assert respuesta.estado == EstadoDialogo.RECOLECCION
    assert respuesta.respuesta.count("?") == 1

    respuesta = gestor.procesar_turno("desde ayer", respuesta.sesion_id)
    assert "intenso" in respuesta.respuesta
    respuesta = gestor.procesar_turno("un poco", respuesta.sesion_id)
    assert "enfermedad crónica" in respuesta.respuesta
    respuesta = gestor.procesar_turno("no", respuesta.sesion_id)

    assert respuesta.estado == EstadoDialogo.ORIENTACION
    assert respuesta.requiere_respuesta
    assert respuesta.riesgo.nivel == NivelRiesgo.LEVE
    assert "tos seca" in respuesta.respuesta.casefold()
    assert "NO constituye un diagnóstico" in respuesta.respuesta


def test_acepta_mas_informacion_despues_de_la_orientacion_y_recalcula() -> None:
    gestor = _gestor()
    respuesta = gestor.procesar_turno("tengo tos")
    respuesta = gestor.procesar_turno("desde ayer", respuesta.sesion_id)
    respuesta = gestor.procesar_turno("un poco", respuesta.sesion_id)
    respuesta = gestor.procesar_turno("no", respuesta.sesion_id)

    assert respuesta.estado == EstadoDialogo.ORIENTACION
    assert respuesta.requiere_respuesta

    respuesta = gestor.procesar_turno(
        "ahora también tengo fiebre",
        respuesta.sesion_id,
    )
    estado = gestor.obtener_estado(respuesta.sesion_id)

    assert estado is not None
    assert respuesta.estado == EstadoDialogo.ORIENTACION
    assert respuesta.requiere_respuesta
    assert respuesta.riesgo.nivel == NivelRiesgo.LEVE
    assert any(
        mencion.concepto == "SINT_01_FIEBRE" and mencion.asercion == EstadoAsercion.PRESENTE
        for mencion in estado.menciones
    )


def test_bandera_roja_agregada_despues_de_orientacion_finaliza_por_emergencia() -> None:
    gestor = _gestor()
    respuesta = gestor.procesar_turno("tengo tos")
    respuesta = gestor.procesar_turno("desde ayer", respuesta.sesion_id)
    respuesta = gestor.procesar_turno("un poco", respuesta.sesion_id)
    respuesta = gestor.procesar_turno("no", respuesta.sesion_id)

    respuesta = gestor.procesar_turno("ahora me duele el pecho", respuesta.sesion_id)

    assert respuesta.estado == EstadoDialogo.EMERGENCIA_FINALIZADA
    assert respuesta.riesgo.nivel == NivelRiesgo.EMERGENCIA
    assert not respuesta.requiere_respuesta


def test_correccion_de_sintoma_reemplaza_negacion_anterior() -> None:
    gestor = _gestor()
    respuesta = gestor.procesar_turno("no me duele el pecho")
    respuesta = gestor.procesar_turno("ah no, sí me duele el pecho", respuesta.sesion_id)

    assert respuesta.estado == EstadoDialogo.EMERGENCIA_FINALIZADA
    assert respuesta.riesgo.nivel == NivelRiesgo.EMERGENCIA


def test_negacion_nueva_cancela_pregunta_opcional_que_ya_no_aplica() -> None:
    gestor = _gestor()
    respuesta = gestor.procesar_turno("tengo tos")
    assert "Desde cuándo" in respuesta.respuesta

    respuesta = gestor.procesar_turno("ya no tengo tos", respuesta.sesion_id)
    estado = gestor.obtener_estado(respuesta.sesion_id)

    assert estado is not None
    assert estado.dato_pendiente == "sintomas"
    assert "molestia o síntoma" in respuesta.respuesta
    tos = next(mencion for mencion in estado.menciones if mencion.concepto == "SINT_03_TOS")
    assert tos.asercion == EstadoAsercion.NEGADO


def test_corazon_aislado_prioriza_confirmacion_y_ambiguedad_escala() -> None:
    gestor = _gestor()
    respuesta = gestor.procesar_turno("corazon")

    assert respuesta.estado == EstadoDialogo.CONFIRMACION_BANDERA
    assert respuesta.riesgo.requiere_confirmacion
    assert respuesta.respuesta.count("?") == 1

    respuesta = gestor.procesar_turno("no se", respuesta.sesion_id)
    assert respuesta.estado == EstadoDialogo.EMERGENCIA_FINALIZADA
    assert respuesta.riesgo.nivel == NivelRiesgo.EMERGENCIA


def test_negacion_clara_resuelve_confirmacion_de_bandera_probable() -> None:
    gestor = _gestor()
    respuesta = gestor.procesar_turno("corazon")
    respuesta = gestor.procesar_turno("no", respuesta.sesion_id)

    assert respuesta.estado == EstadoDialogo.RECOLECCION
    assert respuesta.riesgo.nivel != NivelRiesgo.EMERGENCIA
    estado = gestor.obtener_estado(respuesta.sesion_id)
    assert estado is not None
    assert any(
        mencion.concepto == "BR_01_DOLOR_TORACICO" and mencion.asercion == EstadoAsercion.NEGADO
        for mencion in estado.menciones
    )


def test_paciente_tercero_y_respuesta_corta_de_edad() -> None:
    gestor = _gestor()
    respuesta = gestor.procesar_turno("mi hijo tiene fiebre")
    assert respuesta.estado == EstadoDialogo.IDENTIFICAR_PACIENTE
    assert respuesta.respuesta.count("?") == 1

    respuesta = gestor.procesar_turno("8 anos", respuesta.sesion_id)
    estado = gestor.obtener_estado(respuesta.sesion_id)

    assert estado is not None
    assert estado.sujeto_paciente == "mi hijo"
    edad = next(entidad for entidad in estado.entidades if entidad.tipo == "edad")
    assert edad.valor_normalizado == 8
    assert edad.sujeto == "mi hijo"


def test_correccion_de_paciente_reasigna_el_contexto() -> None:
    gestor = _gestor()
    respuesta = gestor.procesar_turno("mi hijo tiene tos")
    respuesta = gestor.procesar_turno("no, me referia a mi papa", respuesta.sesion_id)
    estado = gestor.obtener_estado(respuesta.sesion_id)

    assert estado is not None
    assert estado.sujeto_paciente == "mi papa"
    assert respuesta.estado == EstadoDialogo.IDENTIFICAR_PACIENTE
    assert "mi papa" in respuesta.respuesta


def test_mensajes_sin_sentido_no_producen_bucles_ni_ficha_clinica() -> None:
    gestor = _gestor()
    respuesta = gestor.procesar_turno("asdf qwerty")
    for texto in ("...", "no se", "???"):
        if not respuesta.requiere_respuesta:
            break
        respuesta = gestor.procesar_turno(texto, respuesta.sesion_id)

    assert respuesta.estado == EstadoDialogo.RECOLECCION
    assert respuesta.requiere_respuesta
    assert respuesta.riesgo is None
    assert "ORIENTACIÓN LEVE" not in respuesta.respuesta
    assert respuesta.turnos <= 4


@pytest.mark.parametrize("mensaje", ["no quiero", "no te voy a decir", "déjalo así", "nada"])
def test_rechazo_sin_sintomas_responde_con_empatia_y_sigue_abierto(mensaje: str) -> None:
    respuesta = _gestor().procesar_turno(mensaje)

    assert respuesta.estado == EstadoDialogo.RECOLECCION
    assert respuesta.requiere_respuesta
    assert respuesta.riesgo is None
    assert "respeto tu espacio" in respuesta.respuesta
    assert "106" in respuesta.respuesta
    assert "ORIENTACIÓN LEVE" not in respuesta.respuesta


@pytest.mark.parametrize(
    "mensaje",
    ["no me duele nada", "estoy bien", "ninguno"],
)
def test_ausencia_de_malestar_no_genera_orientacion_leve(mensaje: str) -> None:
    respuesta = _gestor().procesar_turno(mensaje)

    assert respuesta.estado == EstadoDialogo.RECOLECCION
    assert respuesta.requiere_respuesta
    assert respuesta.riesgo is None
    assert "me alegra saber" in respuesta.respuesta.casefold()
    assert "medicina general" not in respuesta.respuesta.casefold()
    assert "ORIENTACIÓN LEVE" not in respuesta.respuesta


def test_sin_sintomas_no_llama_al_motor_y_acepta_sintoma_en_turno_posterior(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def motor_no_esperado(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("No debe evaluarse el riesgo si no hay síntomas.")

    gestor = _gestor()
    with monkeypatch.context() as sin_motor:
        sin_motor.setattr("triaje.gestor_dialogo.evaluar_riesgo", motor_no_esperado)
        inicio = gestor.iniciar_conversacion()
        rechazo = gestor.procesar_turno("no quiero", inicio.sesion_id)

    assert rechazo.riesgo is None
    assert rechazo.requiere_respuesta

    respuesta = gestor.procesar_turno("tengo tos", inicio.sesion_id)
    assert respuesta.riesgo is not None
    assert respuesta.estado == EstadoDialogo.RECOLECCION
    assert "Desde cuándo" in respuesta.respuesta


@pytest.mark.parametrize(
    "mensaje",
    ["", "hola", "gracias", "idiota", "capital de Francia", "no se"],
)
def test_entradas_no_clinicas_reciben_redireccion_amable(mensaje: str) -> None:
    respuesta = _gestor().procesar_turno(mensaje)

    assert respuesta.requiere_respuesta
    assert respuesta.respuesta
    assert respuesta.respuesta.count("?") == 1


def test_limite_configurado_cierra_dialogo_no_cooperativo() -> None:
    gestor = _gestor()
    respuesta = gestor.procesar_turno("mi hijo tiene fiebre")
    sesion_id = respuesta.sesion_id
    max_turnos = cargar_base_conocimiento().config_doc.conversacion.max_turnos

    while respuesta.requiere_respuesta and respuesta.turnos < max_turnos:
        respuesta = gestor.procesar_turno("xyz", sesion_id)
        assert respuesta.respuesta.count("?") <= 1

    assert respuesta.estado == EstadoDialogo.ORIENTACION
    assert respuesta.turnos == max_turnos
    assert respuesta.requiere_respuesta


def test_ttl_expira_sesion_sin_persistirla() -> None:
    ahora = [100.0]
    gestor = _gestor(ttl_segundos=5, reloj=lambda: ahora[0])
    respuesta = gestor.iniciar_conversacion()
    ahora[0] += 5

    assert gestor.obtener_estado(respuesta.sesion_id) is None

    renovada = gestor.procesar_turno("tengo fiebre", respuesta.sesion_id)
    assert renovada.sesion_id != respuesta.sesion_id
    assert renovada.turnos == 1
