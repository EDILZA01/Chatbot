"""Pruebas de priorización, excepciones de seguridad y propiedades monotónicas."""

from __future__ import annotations

from typing import Literal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from triaje.ambiguedad import AmbiguedadClinica
from triaje.asercion import EstadoAsercion
from triaje.config_loader import cargar_base_conocimiento
from triaje.extraccion import EntidadClinica, MencionExtraida, extraer_menciones
from triaje.motor_riesgo import NivelRiesgo, evaluar_riesgo

BASE = cargar_base_conocimiento()
ORDEN = {
    NivelRiesgo.LEVE: 0,
    NivelRiesgo.MODERADO: 1,
    NivelRiesgo.URGENTE: 2,
    NivelRiesgo.EMERGENCIA: 3,
}

FRASES_BANDERAS = {
    "BR_01_DOLOR_TORACICO": (
        "dolor torácico",
        "opresión torácica",
        "dolor precordial",
    ),
    "BR_02_DISNEA_AGUDA": (
        "dificultad respiratoria intensa",
        "disnea aguda",
        "falta de aire severa",
    ),
    "BR_03_PERDIDA_CONCIENCIA": (
        "pérdida de conciencia",
        "síncope",
        "desmayo súbito",
    ),
    "BR_04_SANGRADO_GRAVE": (
        "hemorragia abundante",
        "hematemesis",
        "vómito con sangre",
    ),
    "BR_05_CONVULSIONES": (
        "convulsiones",
        "crisis convulsiva",
        "ataque epiléptico",
    ),
    "BR_06_SIGNOS_ACV": (
        "signos de accidente cerebrovascular",
        "parálisis facial súbita",
        "disartria súbita",
    ),
    "BR_07_ANAFILAXIA": (
        "anafilaxia",
        "choque anafiláctico",
        "reacción alérgica grave",
    ),
    "BR_08_CONFUSION_SUBITA": (
        "confusión súbita",
        "desorientación aguda",
        "delirio agudo",
    ),
    "BR_09_ABDOMEN_AGUDO": (
        "abdomen agudo",
        "rigidez abdominal severa",
        "dolor abdominal insoportable",
    ),
    "BR_10_MENINGISMO": (
        "rigidez de cuello con fiebre",
        "rigidez de nuca con fiebre",
        "signos meníngeos febriles",
    ),
    "BR_11_CRISIS_SALUD_MENTAL": (
        "ideación suicida activa",
        "ideas de hacerse daño",
        "intento de autolesión",
    ),
    "BR_12_INTOXICACION_AGUDA": (
        "intoxicación aguda",
        "sobredosis de medicamentos",
        "ingesta de sustancia tóxica",
    ),
    "BR_13_FIEBRE_PETEQUIAS": (
        "fiebre con petequias",
        "fiebre alta con púrpura",
        "exantema hemorrágico con fiebre",
    ),
}


def _mencion(
    concepto: str,
    asercion: EstadoAsercion,
    *,
    confianza: float = 0.96,
    tipo: str | None = None,
    alerta: Literal["PROBABLE", "CONFIRMADA"] | None = None,
    sujeto: str = "usuario",
) -> MencionExtraida:
    texto = concepto.casefold()
    es_bandera = concepto.startswith("BR_")
    return MencionExtraida(
        concepto=concepto,
        nombre_concepto=concepto,
        texto_original=texto,
        offset=0,
        start_char=0,
        end_char=len(texto),
        asercion=asercion,
        clausula_id=0,
        sujeto=sujeto,
        confianza=confianza,
        tipo=tipo or ("bandera_roja" if es_bandera else "sintoma"),
        capa="exacta",
        nivel_alerta=alerta,
        requiere_confirmacion=alerta == "PROBABLE",
        traza=[],
    )


@pytest.mark.parametrize(
    ("concepto", "frase"),
    [(concepto, frase) for concepto, frases in FRASES_BANDERAS.items() for frase in frases],
)
def test_tres_formas_activan_cada_bandera_roja(concepto: str, frase: str) -> None:
    resultado = extraer_menciones(frase, usar_semantica=False)
    salida = evaluar_riesgo(
        resultado.menciones,
        resultado.entidades,
        resultado.ambiguedades,
        base=BASE,
    )
    assert any(b.concepto == concepto for b in salida.banderas), (concepto, frase)
    assert salida.nivel == NivelRiesgo.EMERGENCIA
    assert salida.motivo.startswith("Se activó EMERGENCIA porque")
    assert salida.puntaje > 0


def test_cobertura_de_banderas_del_yaml() -> None:
    assert set(FRASES_BANDERAS) == {bandera.id for bandera in BASE.banderas_rojas}
    assert all(len(frases) == 3 for frases in FRASES_BANDERAS.values())


def test_frase_integral_termina_en_emergencia_y_no_reactiva_negaciones() -> None:
    texto = (
        "no me duele la cabeza, pero sí tengo mucha fiebre y el corazón "
        "pero no me duele el pechi sino adentro"
    )
    extraido = extraer_menciones(texto, usar_semantica=False)
    riesgo = evaluar_riesgo(
        extraido.menciones,
        extraido.entidades,
        extraido.ambiguedades,
        base=BASE,
    )
    assert riesgo.nivel == NivelRiesgo.EMERGENCIA
    assert "torácica" in riesgo.motivo.casefold() or "cardíaca" in riesgo.motivo.casefold()
    assert any(b.estado == "NEGADA" for b in riesgo.banderas)
    assert riesgo.model_dump_json()
    assert {
        "nivel",
        "motivo",
        "banderas",
        "puntaje",
        "traza",
        "requiere_confirmacion",
    } <= set(riesgo.model_dump())


@pytest.mark.parametrize("concepto", sorted(FRASES_BANDERAS))
def test_bandera_roja_negada_no_activa_emergencia(concepto: str) -> None:
    riesgo = evaluar_riesgo(
        [_mencion(concepto, EstadoAsercion.NEGADO)],
        base=BASE,
    )
    assert riesgo.nivel != NivelRiesgo.EMERGENCIA
    assert riesgo.banderas[0].estado == "NEGADA"
    assert riesgo.puntaje == 0


def test_bandera_roja_negada_para_otra_persona_conserva_sujeto_y_no_es_emergencia() -> None:
    extraido = extraer_menciones(
        "mi hijo no tiene dificultad respiratoria intensa",
        usar_semantica=False,
    )
    bandera = next(
        mencion for mencion in extraido.menciones if mencion.concepto == "BR_02_DISNEA_AGUDA"
    )
    assert bandera.asercion == EstadoAsercion.NEGADO
    assert bandera.sujeto == "mi hijo"
    resultado = evaluar_riesgo(
        extraido.menciones,
        extraido.entidades,
        extraido.ambiguedades,
        base=BASE,
    )
    assert resultado.nivel != NivelRiesgo.EMERGENCIA


def test_bandera_incierta_baja_pide_una_confirmacion_prioritaria() -> None:
    flag = _mencion(
        "BR_01_DOLOR_TORACICO",
        EstadoAsercion.INCIERTO,
        confianza=0.42,
        alerta="PROBABLE",
    )
    resultado = evaluar_riesgo([flag], base=BASE)
    assert resultado.nivel == NivelRiesgo.URGENTE
    assert resultado.requiere_confirmacion
    assert sum(b.requiere_confirmacion for b in resultado.banderas) == 1


def test_ambiguedad_de_bandera_probable_sin_mencion_pide_confirmacion() -> None:
    ambiguedad = AmbiguedadClinica(
        capa="resolucion_ambiguedad",
        resultado="bandera_roja_probable",
        confianza=0.42,
        justificacion="Corazón aislado requiere una pregunta de confirmación.",
        tipo="bandera_roja_probable",
        clausula_id=0,
        pregunta="¿Tiene dolor, presión o palpitaciones?",
        mention_id="BR_01_DOLOR_TORACICO",
    )
    resultado = evaluar_riesgo([], [], [ambiguedad], base=BASE)
    assert resultado.nivel == NivelRiesgo.URGENTE
    assert resultado.requiere_confirmacion
    assert resultado.banderas[0].estado == "PENDIENTE_CONFIRMACION"


@pytest.mark.parametrize(
    ("respuesta", "esperado"),
    [
        ("no", NivelRiesgo.LEVE),
        ("sí", NivelRiesgo.EMERGENCIA),
        ("no estoy seguro", NivelRiesgo.EMERGENCIA),
        (None, NivelRiesgo.EMERGENCIA),
    ],
)
def test_respuesta_a_bandera_probable(respuesta: object, esperado: NivelRiesgo) -> None:
    flag = _mencion(
        "BR_01_DOLOR_TORACICO",
        EstadoAsercion.INCIERTO,
        confianza=0.42,
        alerta="PROBABLE",
    )
    resultado = evaluar_riesgo(
        [flag],
        base=BASE,
        respuestas_confirmacion={"BR_01_DOLOR_TORACICO": respuesta},
    )
    assert resultado.nivel == esperado


def test_bandera_incierta_de_confianza_alta_es_emergencia() -> None:
    flag = _mencion(
        "BR_01_DOLOR_TORACICO",
        EstadoAsercion.INCIERTO,
        confianza=0.90,
        alerta="PROBABLE",
    )
    resultado = evaluar_riesgo([flag], base=BASE)
    assert resultado.nivel == NivelRiesgo.EMERGENCIA
    assert not resultado.requiere_confirmacion


def test_pasado_hipotetico_y_negado_no_activan_emergencia() -> None:
    for estado in (
        EstadoAsercion.NEGADO,
        EstadoAsercion.PASADO,
        EstadoAsercion.HIPOTETICO,
    ):
        resultado = evaluar_riesgo(
            [_mencion("BR_02_DISNEA_AGUDA", estado)],
            base=BASE,
        )
        assert resultado.nivel != NivelRiesgo.EMERGENCIA
    pasado = evaluar_riesgo(
        [_mencion("SINT_01_FIEBRE", EstadoAsercion.PASADO)],
        base=BASE,
    )
    assert 0 < pasado.puntaje < BASE.sintomas[0].peso_riesgo


def test_fiebre_alta_y_sintoma_toracico_afirmado_es_emergencia() -> None:
    texto = "tengo fiebre alta y dolor en el pecho"
    extraido = extraer_menciones(texto, usar_semantica=False)
    resultado = evaluar_riesgo(
        extraido.menciones,
        extraido.entidades,
        extraido.ambiguedades,
        base=BASE,
    )
    assert resultado.nivel == NivelRiesgo.EMERGENCIA
    assert any(t.regla == "R4_FIEBRE_ALTA_MAS_TORAX" for t in resultado.traza)


def test_fiebre_alta_con_torax_incierto_es_urgente_y_pide_confirmacion() -> None:
    fiebre = _mencion("SINT_01_FIEBRE", EstadoAsercion.PRESENTE)
    torax = _mencion(
        "BR_01_DOLOR_TORACICO",
        EstadoAsercion.INCIERTO,
        confianza=0.42,
        alerta="PROBABLE",
    )
    temperatura = EntidadClinica(
        tipo="temperatura",
        texto_original="39",
        offset=0,
        start_char=0,
        end_char=2,
        valor_normalizado=39.0,
        unidad="°C",
        grado_fiebre="alta",
        clausula_id=0,
        sujeto="usuario",
        confianza=0.98,
        traza=[],
    )
    resultado = evaluar_riesgo(
        [fiebre, torax],
        [temperatura],
        base=BASE,
    )
    assert resultado.nivel == NivelRiesgo.URGENTE
    assert resultado.requiere_confirmacion
    assert any(t.regla == "R4_FIEBRE_ALTA_MAS_TORAX" for t in resultado.traza)


@pytest.mark.parametrize(
    ("texto", "nivel_esperado", "regla"),
    [
        ("mi bebé tiene fiebre", NivelRiesgo.URGENTE, "R5_FIEBRE_LACTANTE"),
        ("mi bebé de 2 meses tiene fiebre", NivelRiesgo.EMERGENCIA, "R5_FIEBRE_MENOR_TRES_MESES"),
        (
            "estoy embarazada y tengo sangrado abundante",
            NivelRiesgo.EMERGENCIA,
            "R5_EMBARAZO_CON_SANGRADO",
        ),
        (
            "mi papá tiene 70 años y enfermedad cardíaca y tos",
            NivelRiesgo.URGENTE,
            "R5_ADULTO_MAYOR_CARDIOPATIA",
        ),
        ("tengo las defensas bajas y fiebre", NivelRiesgo.URGENTE, "R5_INMUNOSUPRESION"),
    ],
)
def test_poblaciones_y_combinaciones_especiales(
    texto: str,
    nivel_esperado: NivelRiesgo,
    regla: str,
) -> None:
    extraido = extraer_menciones(texto, usar_semantica=False)
    resultado = evaluar_riesgo(
        extraido.menciones,
        extraido.entidades,
        extraido.ambiguedades,
        base=BASE,
    )
    assert resultado.nivel == nivel_esperado
    assert any(item.regla == regla for item in resultado.traza)


def test_comorbilidad_negada_no_dispara_regla_de_poblacion() -> None:
    extraido = extraer_menciones(
        "tengo 70 años, no tengo enfermedad cardíaca y tos",
        usar_semantica=False,
    )
    cardiopatia = next(
        item
        for item in extraido.entidades
        if item.tipo == "comorbilidad" and item.valor_normalizado == "enfermedad_cardiaca"
    )
    assert cardiopatia.asercion == EstadoAsercion.NEGADO
    resultado = evaluar_riesgo(
        extraido.menciones,
        extraido.entidades,
        extraido.ambiguedades,
        base=BASE,
    )
    assert not any(item.regla == "R5_ADULTO_MAYOR_CARDIOPATIA" for item in resultado.traza)


def test_puntaje_usa_umbral_configurado_y_deduplica_menciones() -> None:
    sintomas = BASE.sintomas
    menciones = [
        _mencion(sintomas[0].id, EstadoAsercion.PRESENTE),
        _mencion(sintomas[0].id, EstadoAsercion.PRESENTE),
    ]
    simple = evaluar_riesgo(menciones, base=BASE)
    assert simple.puntaje == pytest.approx(sintomas[0].peso_riesgo)
    acumulado = evaluar_riesgo(
        [_mencion(sintoma.id, EstadoAsercion.PRESENTE) for sintoma in sintomas],
        base=BASE,
    )
    assert acumulado.nivel == NivelRiesgo.URGENTE


def test_monotonicidad_de_emergencia_hasta_negacion_de_la_misma_bandera() -> None:
    inicial = extraer_menciones("me ahogo", usar_semantica=False)
    riesgo_inicial = evaluar_riesgo(
        inicial.menciones,
        inicial.entidades,
        inicial.ambiguedades,
        base=BASE,
    )
    assert riesgo_inicial.nivel == NivelRiesgo.EMERGENCIA

    sin_negacion = extraer_menciones("tengo tos", usar_semantica=False)
    conservado = evaluar_riesgo(
        sin_negacion.menciones,
        sin_negacion.entidades,
        sin_negacion.ambiguedades,
        base=BASE,
        riesgo_previo=riesgo_inicial,
    )
    assert conservado.nivel == NivelRiesgo.EMERGENCIA

    negacion = extraer_menciones("no me ahogo", usar_semantica=False)
    liberado = evaluar_riesgo(
        negacion.menciones,
        negacion.entidades,
        negacion.ambiguedades,
        base=BASE,
        riesgo_previo=riesgo_inicial,
    )
    assert liberado.nivel != NivelRiesgo.EMERGENCIA
    assert any(t.regla == "R7_MONOTONICIDAD" for t in liberado.traza)


def test_emergencia_por_fiebre_en_lactante_baja_solo_al_negar_esa_fiebre() -> None:
    inicial = extraer_menciones("mi bebé de 2 meses tiene fiebre", usar_semantica=False)
    riesgo_inicial = evaluar_riesgo(
        inicial.menciones,
        inicial.entidades,
        inicial.ambiguedades,
        base=BASE,
    )
    assert riesgo_inicial.nivel == NivelRiesgo.EMERGENCIA

    negacion = extraer_menciones(
        "mi bebé de 2 meses no tiene fiebre",
        usar_semantica=False,
    )
    riesgo_negado = evaluar_riesgo(
        negacion.menciones,
        negacion.entidades,
        negacion.ambiguedades,
        base=BASE,
        riesgo_previo=riesgo_inicial,
    )
    assert riesgo_negado.nivel != NivelRiesgo.EMERGENCIA


@settings(max_examples=80)
@given(
    concepto=st.sampled_from([sintoma.id for sintoma in BASE.sintomas]),
    estado=st.sampled_from(
        [EstadoAsercion.PRESENTE, EstadoAsercion.INCIERTO, EstadoAsercion.PASADO]
    ),
    bandera=st.sampled_from(sorted(FRASES_BANDERAS)),
)
def test_propiedad_agregar_mencion_negada_no_sube_riesgo(
    concepto: str,
    estado: EstadoAsercion,
    bandera: str,
) -> None:
    menciones = [_mencion(concepto, estado)]
    antes = evaluar_riesgo(menciones, base=BASE)
    despues = evaluar_riesgo(
        [*menciones, _mencion(bandera, EstadoAsercion.NEGADO)],
        base=BASE,
    )
    assert ORDEN[despues.nivel] <= ORDEN[antes.nivel]


@settings(max_examples=80)
@given(
    conceptos=st.lists(
        st.sampled_from([sintoma.id for sintoma in BASE.sintomas]),
        unique=True,
        max_size=8,
    ),
    bandera=st.sampled_from(sorted(FRASES_BANDERAS)),
)
def test_propiedad_agregar_bandera_afirmada_no_baja_riesgo(
    conceptos: list[str],
    bandera: str,
) -> None:
    menciones = [_mencion(concepto, EstadoAsercion.PRESENTE) for concepto in conceptos]
    antes = evaluar_riesgo(menciones, base=BASE)
    despues = evaluar_riesgo(
        [*menciones, _mencion(bandera, EstadoAsercion.PRESENTE)],
        base=BASE,
    )
    assert ORDEN[despues.nivel] >= ORDEN[antes.nivel]
