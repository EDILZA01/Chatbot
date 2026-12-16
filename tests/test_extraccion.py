"""Pruebas end-to-end de extracción por capas y resolución de ambigüedades."""

from __future__ import annotations

import unicodedata

import pytest

from triaje.asercion import EstadoAsercion
from triaje.extraccion import extraer_menciones
from triaje.preprocesamiento import preprocesar


def _hallar(resultado, concepto: str):
    encontrados = [m for m in resultado.menciones if m.concepto == concepto]
    assert encontrados, f"No se encontró {concepto}: {resultado.menciones}"
    return encontrados[0]


def test_frase_integral_es_bandera_probable_y_preserva_negaciones() -> None:
    texto = (
        "no me duele la cabeza, pero sí tengo mucha fiebre y el corazón "
        "pero no me duele el pechi sino adentro"
    )
    resultado = extraer_menciones(texto, usar_semantica=False)
    cabeza = _hallar(resultado, "SINT_02_CEFALEA_LEVE")
    fiebre = _hallar(resultado, "SINT_01_FIEBRE")
    pecho = next(
        m
        for m in resultado.menciones
        if m.concepto == "BR_01_DOLOR_TORACICO" and m.asercion == EstadoAsercion.NEGADO
    )
    bandera = next(
        m
        for m in resultado.menciones
        if m.concepto == "BR_01_DOLOR_TORACICO"
        and m.nivel_alerta == "PROBABLE"
        and m.asercion == EstadoAsercion.PRESENTE
    )

    assert cabeza.asercion == EstadoAsercion.NEGADO
    assert fiebre.asercion == EstadoAsercion.PRESENTE
    assert fiebre.intensidad == "alta"
    assert bandera.confianza >= 0.85
    assert bandera.parte_cuerpo == "corazon"
    assert bandera.requiere_confirmacion
    assert pecho.nivel_alerta is None
    assert any(
        ambig.tipo == "bandera_roja_probable" and ambig.confianza >= 0.85
        for ambig in resultado.ambiguedades
    )
    assert resultado.model_dump_json()
    for mencion in resultado.menciones:
        assert texto[mencion.start_char : mencion.end_char] == mencion.texto_original


def test_me_duele_pide_aclaracion_y_corazon_aislado_no_se_descarta() -> None:
    dolor = extraer_menciones("me duele", usar_semantica=False)
    assert any(a.tipo == "sintoma_sin_localizacion" for a in dolor.ambiguedades)
    assert any("parte del cuerpo" in a.pregunta for a in dolor.ambiguedades)

    corazon = extraer_menciones("corazón", usar_semantica=False)
    bandera = _hallar(corazon, "BR_01_DOLOR_TORACICO")
    assert bandera.asercion == EstadoAsercion.INCIERTO
    assert bandera.nivel_alerta == "PROBABLE"
    assert bandera.confianza < 0.6
    assert bandera.requiere_confirmacion


def test_corazon_con_descriptor_sin_verbo_infiere_sintoma_y_bandera() -> None:
    resultado = extraer_menciones("el corazón con opresión", usar_semantica=False)
    inferida = _hallar(resultado, "DOLOR_CARDIACO_INFERIDO")
    bandera = _hallar(resultado, "BR_01_DOLOR_TORACICO")
    assert inferida.asercion == EstadoAsercion.PRESENTE
    assert inferida.confianza >= 0.8
    assert bandera.nivel_alerta == "PROBABLE"
    assert any(a.tipo == "sintoma_inferido" for a in resultado.ambiguedades)

    pecho = extraer_menciones("el pecho opresión", usar_semantica=False)
    assert any(
        m.tipo == "inferencia" and m.relacion == "parte_y_descriptor_sin_verbo"
        for m in pecho.menciones
    )


def test_descriptor_cardiaco_interno_actualiza_baja_confianza() -> None:
    resultado = extraer_menciones(
        "no me duele la cabeza, pero sí tengo fiebre terrible y molestia "
        "cardíaca interna; no es dolor en el pecho exterior",
        usar_semantica=False,
    )
    bandera = next(
        mencion
        for mencion in resultado.menciones
        if mencion.concepto == "BR_01_DOLOR_TORACICO"
        and mencion.asercion == EstadoAsercion.PRESENTE
    )
    assert bandera.confianza >= 0.85


def test_jerga_respiratoria_y_palpitaciones() -> None:
    falta_aire = extraer_menciones("se me va el aire", usar_semantica=False)
    assert _hallar(falta_aire, "BR_02_DISNEA_AGUDA").nivel_alerta == "PROBABLE"

    ahogo = extraer_menciones("me ahogo", usar_semantica=False)
    assert _hallar(ahogo, "BR_02_DISNEA_AGUDA").asercion == EstadoAsercion.PRESENTE

    corazon = extraer_menciones("me late fuerte el corazón", usar_semantica=False)
    assert _hallar(corazon, "BR_01_DOLOR_TORACICO").nivel_alerta == "PROBABLE"
    assert any(
        entity.tipo == "descriptor_dolor" and entity.valor_normalizado == "palpitaciones"
        for entity in corazon.entidades
    )


def test_mensajes_largos_sin_puntuacion_y_contexto_tercero() -> None:
    resultado = extraer_menciones(
        "mi hijo tiene fiebre desde ayer y está con tos toda la noche "
        "además le cuesta respirar pero no tiene dolor de garganta",
        usar_semantica=False,
    )
    fiebre = _hallar(resultado, "SINT_01_FIEBRE")
    garganta = _hallar(resultado, "SINT_04_ODINOFAGIA")
    assert fiebre.asercion == EstadoAsercion.OTRA_PERSONA
    assert fiebre.sujeto == "mi hijo"
    assert garganta.asercion == EstadoAsercion.OTRA_PERSONA
    assert any(
        e.tipo == "duracion" and e.texto_original == "desde ayer" for e in resultado.entidades
    )
    assert any(
        e.tipo == "duracion" and "toda la noche" in e.texto_original for e in resultado.entidades
    )
    assert any(e.tipo == "sujeto" and e.texto_original == "mi hijo" for e in resultado.entidades)


def test_semantica_usa_referencias_y_umbral_conservador() -> None:
    class ModeloSemanticoFalso:
        def encode(self, frases, **_kwargs):
            if isinstance(frases, str):
                frases = [frases]
            vectores = []
            for frase in frases:
                if "sensacion rara persistente" in frase:
                    vectores.append([1.0, 0.0])
                elif frase == "fiebre":
                    vectores.append([1.0, 0.0])
                else:
                    vectores.append([0.0, 1.0])
            return vectores

    resultado = extraer_menciones(
        "sensación rara persistente",
        usar_semantica=True,
        modelo_semantico=ModeloSemanticoFalso(),
    )
    semantica = [m for m in resultado.menciones if m.capa == "semantica"]
    assert semantica
    assert semantica[0].confianza >= resultado.umbral_semantico
    assert resultado.modelo_semantico == "disponible"
    assert resultado.umbral_semantico >= 0.82
    assert any(t.capa == "sentence_transformers" for t in semantica[0].traza)


def test_semantica_inactiva_si_modelo_local_no_esta_disponible(monkeypatch) -> None:
    import triaje.extraccion as modulo

    monkeypatch.setattr(modulo, "_cargar_modelo_semantico", lambda _ruta: None)
    resultado = extraer_menciones("sensación rara persistente", usar_semantica=True)
    assert resultado.modelo_semantico == "no_disponible"
    assert resultado.menciones == []
    assert resultado.model_dump()


def test_fuzzy_detecta_error_residual_y_no_marca_negado_como_presente(monkeypatch) -> None:
    import triaje.asercion as modulo_asercion
    import triaje.extraccion as modulo_extraccion

    def sin_correccion(texto: str):
        resultado = preprocesar(texto)
        tokens = [
            token.model_copy(
                update={
                    "texto_normalizado": token.texto_original.casefold(),
                    "forma_sin_tildes": token.texto_original.casefold(),
                    "fue_corregido": False,
                }
            )
            for token in resultado.tokens
        ]
        return resultado.model_copy(
            update={
                "texto_normalizado": texto.casefold(),
                "texto_sin_tildes": texto.casefold(),
                "tokens": tokens,
                "correcciones": [],
            }
        )

    monkeypatch.setattr(modulo_asercion, "preprocesar", sin_correccion)
    monkeypatch.setattr(modulo_extraccion, "preprocesar", sin_correccion)
    resultado = extraer_menciones("tengo fiebrex", usar_semantica=False)
    m = _hallar(resultado, "SINT_01_FIEBRE")
    assert m.capa == "difusa"
    assert m.confianza >= 0.84
    assert m.texto_original == "fiebrex"

    negado = extraer_menciones("no tengo fiebrex", usar_semantica=False)
    m_negado = _hallar(negado, "SINT_01_FIEBRE")
    assert m_negado.asercion == EstadoAsercion.NEGADO
    assert m_negado.nivel_alerta is None


def test_offsets_unicode_nfd_en_entidades() -> None:
    texto = unicodedata.normalize("NFD", "tengo dolor fuerte desde ayer")
    resultado = extraer_menciones(texto, usar_semantica=False)
    for entidad in resultado.entidades:
        assert texto[entidad.start_char : entidad.end_char] == entidad.texto_original


def test_embarazo_negado_y_edades_referidas_a_terceros() -> None:
    embarazo = extraer_menciones("no estoy embarazada", usar_semantica=False)
    entidad = next(e for e in embarazo.entidades if e.tipo == "embarazo")
    assert entidad.valor_normalizado is False
    assert entidad.asercion == EstadoAsercion.NEGADO

    edad = extraer_menciones("mi hija tiene 8 años", usar_semantica=False)
    entidad_edad = next(e for e in edad.entidades if e.tipo == "edad")
    assert entidad_edad.grupo_etario == "nino"
    assert entidad_edad.sujeto == "mi hija"


CASOS_ENTIDADES: list[tuple[str, str, str]] = [
    # Duración (10)
    ("tengo tos hace 3 días", "duracion", "hace 3 días"),
    ("tengo fiebre desde ayer", "duracion", "desde ayer"),
    ("me duele toda la noche", "duracion", "toda la noche"),
    ("me siento mal como una semana", "duracion", "como una semana"),
    ("me duele desde que desperté", "duracion", "desde que desperté"),
    ("tengo tos por 2 días", "duracion", "por 2 días"),
    ("fiebre hace 1 semana", "duracion", "hace 1 semana"),
    ("me duele desde hace 2 meses", "duracion", "desde hace 2 meses"),
    ("tos toda la tarde", "duracion", "toda la tarde"),
    ("me duele como un mes", "duracion", "como un mes"),
    # Intensidad (15)
    ("dolor 8/10", "intensidad", "8"),
    ("me duele 8/10", "intensidad", "8"),
    ("dolor de 7", "intensidad", "7"),
    ("intensidad 9", "intensidad", "9"),
    ("8/10 de dolor", "intensidad", "8"),
    ("dolor 10/10", "intensidad", "10"),
    ("dolor 1/10", "intensidad", "1"),
    ("dolor terrible", "intensidad", "8-10"),
    ("dolor horrible", "intensidad", "8-10"),
    ("dolor fuerte", "intensidad", "8-10"),
    ("fiebre muy intensa", "intensidad", "8-10"),
    ("me duele bastante", "intensidad", "8-10"),
    ("dolor moderado", "intensidad", "4-7"),
    ("me duele un poco", "intensidad", "4-7"),
    ("dolor leve", "intensidad", "1-3"),
    ("me duele poquito", "intensidad", "1-3"),
    # Temperatura (10)
    ("tengo 39°C", "temperatura", "alta"),
    ("tengo 38.5 grados", "temperatura", "fiebre"),
    ("tengo 39 de fiebre", "temperatura", "alta"),
    ("temperatura 38.5", "temperatura", "fiebre"),
    ("tengo 39", "temperatura", "alta"),
    ("marcó 37.5 grados", "temperatura", "febricula"),
    ("fiebre de 40 grados", "temperatura", "muy_alta"),
    ("estoy con 38°C", "temperatura", "fiebre"),
    ("tengo 38,5 de temperatura", "temperatura", "fiebre"),
    ("me salió 39.2 grados", "temperatura", "alta"),
    # Descriptor de dolor (15)
    ("siento opresión en el pecho", "descriptor_dolor", "opresion"),
    ("tengo presión en el pecho", "descriptor_dolor", "opresion"),
    ("siento un apretón", "descriptor_dolor", "opresion"),
    ("como si me apretaran el pecho", "descriptor_dolor", "opresion"),
    ("tengo una punzada", "descriptor_dolor", "punzada"),
    ("dolor punzante", "descriptor_dolor", "punzada"),
    ("siento una hincada", "descriptor_dolor", "punzada"),
    ("me da un pinchazo", "descriptor_dolor", "punzada"),
    ("tengo ardor", "descriptor_dolor", "ardor"),
    ("siento quemazón", "descriptor_dolor", "ardor"),
    ("me quema el pecho", "descriptor_dolor", "ardor"),
    ("siento peso en el pecho", "descriptor_dolor", "peso"),
    ("me da pesadez", "descriptor_dolor", "peso"),
    ("el dolor se va al brazo", "descriptor_dolor", "irradiacion"),
    ("me corre hasta la mandíbula", "descriptor_dolor", "irradiacion"),
    # Comorbilidad (13)
    ("tengo diabetes", "comorbilidad", "diabetes"),
    ("soy diabético", "comorbilidad", "diabetes"),
    ("tengo hipertensión", "comorbilidad", "hipertension"),
    ("tengo presión alta", "comorbilidad", "hipertension"),
    ("padezco asma", "comorbilidad", "asma"),
    ("soy asmática", "comorbilidad", "asma"),
    ("tengo enfermedad cardíaca", "comorbilidad", "enfermedad_cardiaca"),
    ("tengo problemas del corazón", "comorbilidad", "enfermedad_cardiaca"),
    ("tengo enfermedad renal", "comorbilidad", "enfermedad_renal"),
    ("tengo insuficiencia renal", "comorbilidad", "enfermedad_renal"),
    ("me diagnosticaron cáncer", "comorbilidad", "cancer"),
    ("tengo EPOC", "comorbilidad", "epoc"),
    ("tengo defensas bajas", "comorbilidad", "inmunosupresion"),
    # Embarazo (5)
    ("estoy embarazada", "embarazo", "True"),
    ("tengo embarazo", "embarazo", "True"),
    ("tengo gestación", "embarazo", "True"),
    ("tengo gestacion", "embarazo", "True"),
    ("estoy gestando", "embarazo", "True"),
    # Edad (12)
    ("tengo 8 años", "edad", "nino"),
    ("tiene 2 meses", "edad", "lactante"),
    ("tengo 16 años", "edad", "adolescente"),
    ("tengo 24 años", "edad", "adulto"),
    ("tengo 60 años", "edad", "adulto_mayor"),
    ("tengo 85 años", "edad", "adulto_mayor"),
    ("tiene 3 semanas", "edad", "lactante"),
    ("tiene 10 meses", "edad", "lactante"),
    ("tengo 12 años", "edad", "adolescente"),
    ("tiene 17 años", "edad", "adolescente"),
    ("mi bebé tiene fiebre", "edad", "lactante"),
    ("mi recién nacido tiene tos", "edad", "lactante"),
]


@pytest.mark.parametrize(("texto", "tipo", "esperado"), CASOS_ENTIDADES)
def test_matriz_de_entidades_80_casos(texto: str, tipo: str, esperado: str) -> None:
    assert len(CASOS_ENTIDADES) >= 80
    resultado = extraer_menciones(texto, usar_semantica=False)
    entidad = next((e for e in resultado.entidades if e.tipo == tipo), None)
    assert entidad is not None, f"Falta {tipo} en {texto!r}: {resultado.entidades}"
    actual = (
        entidad.grupo_etario
        if tipo == "edad"
        else entidad.grado_fiebre if tipo == "temperatura" else str(entidad.valor_normalizado)
    )
    assert esperado in str(actual)
