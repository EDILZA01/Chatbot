"""Casos de segmentación de cláusulas y alcance de aserción clínica."""

from __future__ import annotations

import pytest

from triaje.asercion import (
    EstadoAsercion,
    analizar_aserciones,
    detectar_aserciones,
)
from triaje.clausulas import segmentar_clausulas


def _mencion(resultado, fragmento: str, tipo: str | None = None):
    coincidencias = [
        mencion
        for mencion in resultado.menciones
        if fragmento.casefold() in mencion.texto_original.casefold()
        and (tipo is None or mencion.tipo == tipo)
    ]
    assert coincidencias, f"No se encontró '{fragmento}' en {resultado.menciones}"
    return coincidencias[0]


def _concepto(resultado, concepto: str):
    coincidencias = [m for m in resultado.menciones if m.concepto == concepto]
    assert coincidencias, f"No se encontró el concepto '{concepto}'"
    return coincidencias[0]


def test_ejemplo_integral_esperado_escrito_a_mano() -> None:
    texto = (
        "no me duele la cabeza, pero sí tengo mucha fiebre y el corazón "
        "pero no me duele el pechi sino adentro"
    )
    resultado = analizar_aserciones(texto)

    esperado = {
        "SINT_02_CEFALEA_LEVE": EstadoAsercion.NEGADO,
        "SINT_01_FIEBRE": EstadoAsercion.PRESENTE,
        "MOLESTIA_CORAZON": EstadoAsercion.PRESENTE,
        "BR_01_DOLOR_TORACICO": EstadoAsercion.NEGADO,
        "DOLOR_INTERNO": EstadoAsercion.PRESENTE,
    }
    for concepto, estado in esperado.items():
        assert _concepto(resultado, concepto).asercion == estado

    fiebre = _mencion(resultado, "fiebre", "sintoma")
    interno = _mencion(resultado, "adentro")
    assert fiebre.intensidad == "alta"
    assert interno.vinculado_a == "corazon"
    assert interno.relacion == "correccion_sino"
    assert texto[interno.start_char : interno.end_char] == interno.texto_original


def test_conectores_sin_puntuacion_y_herencia_de_predicado() -> None:
    resultado = analizar_aserciones(
        "tengo mucha fiebre y el corazón pero no me duele el pecho sino adentro"
    )
    assert [cl.conector_previo for cl in resultado.clausulas] == [
        None,
        "y",
        "pero",
        "sino",
    ]
    elipsis = resultado.clausulas[1]
    assert elipsis.predicado_heredado
    assert any(m.concepto == "MOLESTIA_CORAZON" for m in resultado.menciones)
    assert _mencion(resultado, "adentro").vinculado_a == "corazon"


def test_ni_ni_y_afirmacion_contrastiva() -> None:
    resultado = analizar_aserciones("ni fiebre ni tos pero sí dolor de garganta")
    assert _mencion(resultado, "fiebre", "sintoma").asercion == EstadoAsercion.NEGADO
    assert _mencion(resultado, "tos", "sintoma").asercion == EstadoAsercion.NEGADO
    garganta = _mencion(resultado, "dolor de garganta", "sintoma")
    assert garganta.asercion == EstadoAsercion.PRESENTE


@pytest.mark.parametrize(
    "texto", ["no tengo fiebre pero si tengo tos", "no tengo fiebre pero sí tengo tos"]
)
def test_afirmacion_contrastiva_con_o_sin_tilde_no_es_condicional(texto: str) -> None:
    resultado = analizar_aserciones(texto)
    assert _mencion(resultado, "fiebre", "sintoma").asercion == EstadoAsercion.NEGADO
    assert _mencion(resultado, "tos", "sintoma").asercion == EstadoAsercion.PRESENTE


def test_negacion_posterior_no_alcanza_una_mencion_separada_por_descriptores() -> None:
    resultado = analizar_aserciones("siento el corazón raro eh no el pecho")
    assert _concepto(resultado, "PARTE_CORAZON").asercion == EstadoAsercion.PRESENTE
    assert _concepto(resultado, "PARTE_TORAX_PECHO").asercion == EstadoAsercion.NEGADO


def test_doble_negacion_y_negacion_aditiva() -> None:
    doble = analizar_aserciones("no es que no me duela la cabeza")
    assert _mencion(doble, "cabeza").asercion == EstadoAsercion.PRESENTE

    coordinada = analizar_aserciones("no tengo fiebre y tos")
    assert _mencion(coordinada, "fiebre", "sintoma").asercion == EstadoAsercion.NEGADO
    assert _mencion(coordinada, "tos", "sintoma").asercion == EstadoAsercion.NEGADO


def test_pasado_y_resolucion_no_se_confunden_con_negacion_actual() -> None:
    resultado = analizar_aserciones("ayer tenía fiebre pero ya no")
    assert _mencion(resultado, "fiebre", "sintoma").asercion == EstadoAsercion.PASADO


def test_incierto_y_otra_persona() -> None:
    incierto = analizar_aserciones("creo que me falta el aire")
    falta_aire = _mencion(incierto, "aire")
    assert falta_aire.asercion == EstadoAsercion.INCIERTO

    tercero = analizar_aserciones("mi hijo tiene fiebre")
    fiebre = _mencion(tercero, "fiebre", "sintoma")
    assert fiebre.asercion == EstadoAsercion.OTRA_PERSONA
    assert fiebre.sujeto == "mi hijo"

    desde_ayer = analizar_aserciones("mi hijo tiene fiebre desde ayer")
    fiebre_actual = _mencion(desde_ayer, "fiebre", "sintoma")
    assert fiebre_actual.asercion == EstadoAsercion.OTRA_PERSONA
    assert fiebre_actual.sujeto == "mi hijo"


def test_contexto_clinico_se_hereda_solo_por_conectores_aditivos() -> None:
    tercero = analizar_aserciones("mi hijo tiene fiebre y tos")
    tos = _mencion(tercero, "tos", "sintoma")
    assert tos.asercion == EstadoAsercion.OTRA_PERSONA
    assert tos.sujeto == "mi hijo"

    temporal = analizar_aserciones("ayer tuve fiebre y tos")
    assert _mencion(temporal, "tos", "sintoma").asercion == EstadoAsercion.PASADO


def test_negacion_postpuesta_y_alcance_termina_en_contraste() -> None:
    resultado = analizar_aserciones("fiebre no, pero sí tengo tos")
    assert _mencion(resultado, "fiebre", "sintoma").asercion == EstadoAsercion.NEGADO
    assert _mencion(resultado, "tos", "sintoma").asercion == EstadoAsercion.PRESENTE


def test_segmentacion_preserva_offsets_y_separa_puntuacion() -> None:
    texto = "No tengo tos, pero sí fiebre. También náuseas"
    clausulas = segmentar_clausulas(texto)
    assert [c.texto.casefold() for c in clausulas] == [
        "no tengo tos",
        "sí fiebre",
        "náuseas",
    ]
    assert [c.conector_previo for c in clausulas] == [None, "pero", "también"]
    for clausula in clausulas:
        assert texto[clausula.start_char : clausula.end_char] == clausula.texto


def test_segmentacion_por_reglas_cuando_spacy_no_carga(monkeypatch) -> None:
    import triaje.clausulas as modulo_clausulas

    monkeypatch.setattr(modulo_clausulas, "_cargar_modelo", lambda _ruta: None)
    clausulas = segmentar_clausulas("tengo fiebre y tos pero no dolor")
    assert [c.texto for c in clausulas] == ["tengo fiebre", "tos", "no dolor"]
    assert all(c.metodo == "reglas" for c in clausulas)


def test_mencion_expone_offsets_clausula_confianza_y_sujeto() -> None:
    texto = "mi mamá tiene fiebre"
    mencion = _mencion(analizar_aserciones(texto), "fiebre")
    assert texto[mencion.offset : mencion.end_char] == mencion.texto_original
    assert mencion.clausula_id == 0
    assert mencion.sujeto == "mi mama"
    assert 0.0 <= mencion.confianza <= 1.0


CASOS_ASERCION: list[tuple[str, str, EstadoAsercion]] = [
    # Presente (16)
    ("tengo fiebre", "fiebre", EstadoAsercion.PRESENTE),
    ("hoy tengo tos seca", "tos", EstadoAsercion.PRESENTE),
    ("me duele la cabeza", "cabeza", EstadoAsercion.PRESENTE),
    ("tengo dolor de garganta", "garganta", EstadoAsercion.PRESENTE),
    ("tengo congestión nasal", "congestión nasal", EstadoAsercion.PRESENTE),
    ("tengo estornudos seguido", "estornudos", EstadoAsercion.PRESENTE),
    ("estoy ronco", "ronco", EstadoAsercion.PRESENTE),
    ("me duele el oído", "oído", EstadoAsercion.PRESENTE),
    ("tengo zumbido en el oído", "zumbido", EstadoAsercion.PRESENTE),
    ("tengo náuseas", "náuseas", EstadoAsercion.PRESENTE),
    ("estoy con vómito de alimentos", "vómito de alimentos", EstadoAsercion.PRESENTE),
    ("tengo diarrea", "diarrea", EstadoAsercion.PRESENTE),
    ("tengo acidez gástrica", "acidez gástrica", EstadoAsercion.PRESENTE),
    ("me arde al orinar", "me arde al orinar", EstadoAsercion.PRESENTE),
    ("tengo mareo leve", "mareo leve", EstadoAsercion.PRESENTE),
    ("me pica la piel", "piel", EstadoAsercion.PRESENTE),
    # Negado (18)
    ("no tengo fiebre", "fiebre", EstadoAsercion.NEGADO),
    ("no tengo tos", "tos", EstadoAsercion.NEGADO),
    ("no me duele la cabeza", "cabeza", EstadoAsercion.NEGADO),
    ("no me duele la garganta", "garganta", EstadoAsercion.NEGADO),
    ("nunca tengo congestión nasal", "congestión nasal", EstadoAsercion.NEGADO),
    ("sin estornudos", "estornudos", EstadoAsercion.NEGADO),
    ("no estoy ronco", "ronco", EstadoAsercion.NEGADO),
    ("no me duele el oído", "oído", EstadoAsercion.NEGADO),
    ("no tengo zumbido en el oído", "zumbido", EstadoAsercion.NEGADO),
    ("no tengo náuseas", "náuseas", EstadoAsercion.NEGADO),
    (
        "no he vomitado, no tengo vómito de alimentos",
        "vómito de alimentos",
        EstadoAsercion.NEGADO,
    ),
    ("diarrea no", "diarrea", EstadoAsercion.NEGADO),
    ("no tengo agruras para nada", "agruras", EstadoAsercion.NEGADO),
    ("nunca me arde al orinar", "me arde al orinar", EstadoAsercion.NEGADO),
    ("tampoco tengo mareo leve", "mareo leve", EstadoAsercion.NEGADO),
    ("no me pica la piel", "piel", EstadoAsercion.NEGADO),
    ("ya no tengo fiebre", "fiebre", EstadoAsercion.NEGADO),
    ("no tengo tos y fiebre tampoco", "tos", EstadoAsercion.NEGADO),
    # Incierto (12)
    ("creo que tengo fiebre", "fiebre", EstadoAsercion.INCIERTO),
    ("tal vez tengo tos", "tos", EstadoAsercion.INCIERTO),
    ("como que me duele la cabeza", "cabeza", EstadoAsercion.INCIERTO),
    ("a veces me duele la garganta", "garganta", EstadoAsercion.INCIERTO),
    ("parece que tengo congestión nasal", "congestión nasal", EstadoAsercion.INCIERTO),
    ("quizás tengo estornudos", "estornudos", EstadoAsercion.INCIERTO),
    ("posiblemente estoy ronco", "ronco", EstadoAsercion.INCIERTO),
    ("no sé si tengo dolor de oído", "oído", EstadoAsercion.INCIERTO),
    ("a lo mejor tengo náuseas", "náuseas", EstadoAsercion.INCIERTO),
    (
        "creo que tengo vómito de alimentos",
        "vómito de alimentos",
        EstadoAsercion.INCIERTO,
    ),
    ("parece que tengo diarrea", "diarrea", EstadoAsercion.INCIERTO),
    ("tal vez me arde al orinar", "me arde al orinar", EstadoAsercion.INCIERTO),
    # Pasado (12)
    ("ayer tuve fiebre", "fiebre", EstadoAsercion.PASADO),
    ("anteayer tuve tos", "tos", EstadoAsercion.PASADO),
    ("ayer me dolía la cabeza", "cabeza", EstadoAsercion.PASADO),
    ("la semana pasada tuve dolor de garganta", "garganta", EstadoAsercion.PASADO),
    ("hace un mes tuve congestión nasal", "congestión nasal", EstadoAsercion.PASADO),
    ("el mes pasado tenía estornudos", "estornudos", EstadoAsercion.PASADO),
    ("antes tenía ronquera", "ronquera", EstadoAsercion.PASADO),
    ("ayer me dolía el oído", "oído", EstadoAsercion.PASADO),
    ("hace meses tuve náuseas", "náuseas", EstadoAsercion.PASADO),
    ("ayer tuve vómito de alimentos", "vómito de alimentos", EstadoAsercion.PASADO),
    ("la semana pasada tuve diarrea", "diarrea", EstadoAsercion.PASADO),
    ("hace años tuve mareo leve", "mareo leve", EstadoAsercion.PASADO),
    # Hipotético (12)
    ("si tengo fiebre te aviso", "fiebre", EstadoAsercion.HIPOTETICO),
    ("si me da tos, descansaré", "tos", EstadoAsercion.HIPOTETICO),
    ("si me llega a doler la cabeza", "cabeza", EstadoAsercion.HIPOTETICO),
    ("si me llega a doler la garganta", "garganta", EstadoAsercion.HIPOTETICO),
    ("por si acaso aparece congestión nasal", "congestión nasal", EstadoAsercion.HIPOTETICO),
    ("si empiezo a tener estornudos", "estornudos", EstadoAsercion.HIPOTETICO),
    ("si estoy ronco", "estoy ronco", EstadoAsercion.HIPOTETICO),
    ("si me llega a doler el oído", "oído", EstadoAsercion.HIPOTETICO),
    ("por si acaso tengo náuseas", "náuseas", EstadoAsercion.HIPOTETICO),
    (
        "si tuviera vómito de alimentos",
        "vómito de alimentos",
        EstadoAsercion.HIPOTETICO,
    ),
    ("si aparece diarrea", "diarrea", EstadoAsercion.HIPOTETICO),
    ("si me arde al orinar", "me arde al orinar", EstadoAsercion.HIPOTETICO),
    # Otra persona (12)
    ("mi mamá tiene fiebre", "fiebre", EstadoAsercion.OTRA_PERSONA),
    ("mi hijo tiene tos", "tos", EstadoAsercion.OTRA_PERSONA),
    ("mi hija tiene dolor de cabeza", "cabeza", EstadoAsercion.OTRA_PERSONA),
    ("mi bebé tiene dolor de garganta", "garganta", EstadoAsercion.OTRA_PERSONA),
    ("mi papá tiene congestión nasal", "congestión nasal", EstadoAsercion.OTRA_PERSONA),
    ("mi hermano tiene estornudos", "estornudos", EstadoAsercion.OTRA_PERSONA),
    ("mi hermana tiene ronquera", "ronquera", EstadoAsercion.OTRA_PERSONA),
    ("mi abuelo tiene dolor de oído", "oído", EstadoAsercion.OTRA_PERSONA),
    ("mi abuela tiene náuseas", "náuseas", EstadoAsercion.OTRA_PERSONA),
    (
        "mi esposo tiene vómito de alimentos",
        "vómito de alimentos",
        EstadoAsercion.OTRA_PERSONA,
    ),
    ("mi esposa tiene diarrea", "diarrea", EstadoAsercion.OTRA_PERSONA),
    ("un familiar tiene mareo leve", "mareo leve", EstadoAsercion.OTRA_PERSONA),
]


@pytest.mark.parametrize(("texto", "fragmento", "esperado"), CASOS_ASERCION)
def test_matriz_de_asercion_mayor_a_80_casos(
    texto: str,
    fragmento: str,
    esperado: EstadoAsercion,
) -> None:
    assert len(CASOS_ASERCION) >= 80
    resultado = analizar_aserciones(texto)
    assert _mencion(resultado, fragmento).asercion == esperado


def test_api_de_lista_sin_perder_campos_de_trazabilidad() -> None:
    menciones = detectar_aserciones("tengo fiebre")
    assert menciones
    assert menciones[0].texto_original == "fiebre"
    assert menciones[0].offset == 6
