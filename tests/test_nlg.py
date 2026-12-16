"""Pruebas de contenido, seguridad y variación de los mensajes finales."""

from __future__ import annotations

from triaje.asercion import EstadoAsercion
from triaje.config_loader import cargar_base_conocimiento
from triaje.extraccion import MencionExtraida
from triaje.motor_riesgo import (
    BanderaRiesgo,
    NivelRiesgo,
    ResultadoRiesgo,
    TrazaRiesgo,
)
from triaje.nlg import GeneradorNLG

BASE = cargar_base_conocimiento()
TOS = next(sintoma for sintoma in BASE.sintomas if sintoma.id == "SINT_03_TOS")
FIEBRE = next(sintoma for sintoma in BASE.sintomas if sintoma.id == "SINT_01_FIEBRE")
TORAX = next(bandera for bandera in BASE.banderas_rojas if bandera.id == "BR_01_DOLOR_TORACICO")
CRISIS_MENTAL = next(
    bandera for bandera in BASE.banderas_rojas if bandera.id == "BR_11_CRISIS_SALUD_MENTAL"
)


def _mencion(
    concepto: str = TOS.id,
    nombre: str = TOS.nombre,
    asercion: EstadoAsercion = EstadoAsercion.PRESENTE,
    confianza: float = 0.96,
) -> MencionExtraida:
    return MencionExtraida(
        concepto=concepto,
        nombre_concepto=nombre,
        texto_original="",
        offset=0,
        start_char=0,
        end_char=0,
        asercion=asercion,
        clausula_id=0,
        sujeto="usuario",
        confianza=confianza,
        tipo="bandera_roja" if concepto.startswith("BR_") else "sintoma",
        capa="exacta",
        traza=[],
    )


def _riesgo(nivel: NivelRiesgo, concepto: str = TOS.id) -> ResultadoRiesgo:
    es_bandera = concepto.startswith("BR_")
    traza = TrazaRiesgo(
        regla="R6_PUNTAJE_BANDERA" if es_bandera else "R6_PUNTAJE_SINTOMA",
        decision="sumado",
        evidencia=f"{concepto}; aserción=PRESENTE; confianza=0.96",
        justificacion="Concepto aceptado por el motor para el caso de prueba.",
    )
    banderas = (
        [
            BanderaRiesgo(
                concepto=concepto,
                nombre=TORAX.nombre,
                texto_original="",
                asercion=EstadoAsercion.PRESENTE,
                confianza=0.96,
                sujeto="usuario",
                estado="ACTIVA",
            )
        ]
        if es_bandera
        else []
    )
    return ResultadoRiesgo(
        nivel=nivel,
        motivo=f"Se asignó nivel {nivel.value} para la prueba.",
        banderas=banderas,
        puntaje=0.5,
        traza=[traza],
        requiere_confirmacion=False,
    )


def test_cada_nivel_tiene_mensaje_distinto_resumen_y_aviso() -> None:
    generador = GeneradorNLG(base=BASE)
    menciones = [_mencion()]
    resultados = [generador.generar(_riesgo(nivel), menciones) for nivel in NivelRiesgo]

    assert len({resultado.mensaje for resultado in resultados}) == 4
    for resultado in resultados:
        assert resultado.nivel.value in resultado.mensaje
        assert TOS.nombre.casefold() in resultado.mensaje.casefold()
        assert BASE.mensajes_doc.avisos_legales.recordatorio_alerta in resultado.mensaje
        assert resultado.especialidad == TOS.especialidad_sugerida


def test_mensajes_conversacionales_sin_sintomas_no_generan_ficha_clinica() -> None:
    generador = GeneradorNLG(base=BASE)
    rechazo = generador.mensaje_sin_sintomas("rechazo")
    ausencia = generador.mensaje_sin_sintomas("ausencia")

    assert "respeto tu espacio" in rechazo
    assert "me alegra saber" in ausencia.casefold()
    for mensaje in (rechazo, ausencia):
        assert BASE.config_doc.telefonos_emergencia.samu.numero in mensaje
        assert "ORIENTACIÓN LEVE" not in mensaje
        assert "no constituye un diagnóstico" not in mensaje.casefold()


def test_emergencia_es_directa_incluye_telefonos_y_no_pregunta() -> None:
    generador = GeneradorNLG(base=BASE)
    resultado = generador.generar(
        _riesgo(NivelRiesgo.EMERGENCIA, TORAX.id),
        [_mencion(TORAX.id, TORAX.nombre)],
    )

    assert "Por lo que" in resultado.mensaje
    assert "no puedo descartar un problema que necesita atención inmediata" in (
        resultado.mensaje.casefold()
    )
    assert BASE.config_doc.telefonos_emergencia.samu.numero in resultado.mensaje
    assert BASE.config_doc.telefonos_emergencia.bomberos.numero in resultado.mensaje
    assert "urgencias" in resultado.mensaje.casefold()
    assert "?" not in resultado.mensaje
    assert "¿" not in resultado.mensaje
    assert BASE.mensajes_doc.avisos_legales.recordatorio_alerta in resultado.mensaje


def test_emergencia_de_salud_mental_incluye_linea_minsa_configurada() -> None:
    resultado = GeneradorNLG(base=BASE).generar(
        _riesgo(NivelRiesgo.EMERGENCIA, CRISIS_MENTAL.id),
        [_mencion(CRISIS_MENTAL.id, CRISIS_MENTAL.nombre)],
    )

    assert BASE.config_doc.telefonos_emergencia.minsa_salud.numero in resultado.mensaje
    assert BASE.config_doc.telefonos_emergencia.samu.numero in resultado.mensaje


def test_el_resumen_omite_menciones_que_el_motor_no_valido() -> None:
    generador = GeneradorNLG(base=BASE)
    resultado = generador.generar(
        _riesgo(NivelRiesgo.LEVE),
        [
            _mencion(TOS.id, TOS.nombre),
            _mencion(FIEBRE.id, FIEBRE.nombre),
        ],
    )

    assert TOS.nombre.casefold() in resultado.mensaje.casefold()
    assert FIEBRE.nombre.casefold() not in resultado.mensaje.casefold()


def test_incertidumbre_se_expresa_sin_confirmar_el_sintoma() -> None:
    generador = GeneradorNLG(base=BASE)
    posible_tos = _mencion(asercion=EstadoAsercion.INCIERTO)

    resultado = generador.generar(_riesgo(NivelRiesgo.MODERADO), [posible_tos])

    assert resultado.resumen.startswith("podría tratarse")
    assert resultado.resumen in resultado.mensaje


def test_baja_confianza_se_indica_y_no_genera_especialidad_especifica() -> None:
    generador = GeneradorNLG(base=BASE)
    menciones = [_mencion(confianza=0.70)]

    resultado = generador.generar(_riesgo(NivelRiesgo.LEVE), menciones)

    assert resultado.resumen.startswith("podría tratarse")
    assert resultado.especialidad == "Medicina General"


def test_variantes_de_apertura_rotan_de_forma_controlada() -> None:
    generador = GeneradorNLG(base=BASE)
    riesgo = _riesgo(NivelRiesgo.LEVE)

    primero = generador.generar(riesgo, [_mencion()])
    segundo = generador.generar(riesgo, [_mencion()])

    assert primero.mensaje != segundo.mensaje
    assert primero.resumen == segundo.resumen


def test_reescritor_valido_conserva_datos_criticos() -> None:
    generador = GeneradorNLG(
        base=BASE,
        reescritor=lambda texto: f"{texto}\nGracias por compartirlo.",
        habilitar_reescritura=True,
    )

    resultado = generador.generar(
        _riesgo(NivelRiesgo.EMERGENCIA, TORAX.id),
        [_mencion(TORAX.id, TORAX.nombre)],
    )

    assert resultado.reescritura_aplicada
    assert not resultado.reescritura_rechazada
    assert "Gracias por compartirlo." in resultado.mensaje
    assert BASE.config_doc.telefonos_emergencia.samu.numero in resultado.mensaje
    assert BASE.mensajes_doc.avisos_legales.recordatorio_alerta in resultado.mensaje


def test_reescritor_no_puede_cambiar_telefono_o_inventar_una_causa() -> None:
    for reescritor in (
        lambda texto: texto.replace("106", "911"),
        lambda texto: f"{texto} La causa es neumonía.",
        lambda texto: texto.replace("EMERGENCIA", "LEVE"),
        lambda texto: texto.replace(
            BASE.mensajes_doc.avisos_legales.recordatorio_alerta,
            "",
        ),
    ):
        generador = GeneradorNLG(
            base=BASE,
            reescritor=reescritor,
            habilitar_reescritura=True,
        )
        resultado = generador.generar(
            _riesgo(NivelRiesgo.EMERGENCIA, TORAX.id),
            [_mencion(TORAX.id, TORAX.nombre)],
            variante=0,
        )

        assert resultado.reescritura_rechazada
        assert not resultado.reescritura_aplicada
        assert "106" in resultado.mensaje
        assert "neumonía" not in resultado.mensaje.casefold()


def test_reescritura_opcional_esta_desactivada_por_defecto() -> None:
    llamadas = 0

    def reescribir(texto: str) -> str:
        nonlocal llamadas
        llamadas += 1
        return texto

    generador = GeneradorNLG(base=BASE, reescritor=reescribir)
    resultado = generador.generar(_riesgo(NivelRiesgo.LEVE), [_mencion()])

    assert llamadas == 0
    assert not resultado.reescritura_aplicada
    assert not resultado.reescritura_rechazada
