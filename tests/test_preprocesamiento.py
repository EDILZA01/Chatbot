"""Suite de pruebas para `src/triaje/preprocesamiento.py` (Fase 2).

Incluye:
- Caso maestro obligatorio del enunciado con verificación exacta de offsets.
- 55 frases ruidosas (errores ortográficos, rapidfuzz puro, sin tildes, mayúsculas,
  alargamientos, abreviaturas de chat, emojis y dictado por voz sin puntuación).
- 25 frases con palabras válidas cotidianas y cuasi-homógrafos que NO deben
  sobrecorregirse, más barrido completo del 100 % de `palabras_protegidas`.
- Verificación de equivalencia sin tildes preservando la `ñ` y ausencia de PII en logs.
- Pruebas basadas en propiedades con Hypothesis sobre trazabilidad de offsets Unicode.
"""

from __future__ import annotations

import logging
import unicodedata

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from triaje.config_loader import cargar_base_conocimiento
from triaje.preprocesamiento import (
    equivalen_sin_tildes,
    preprocesar,
    quitar_tildes,
)


def _verificar_offsets_exactos(texto: str) -> None:
    """Comprueba el invariante de trazabilidad carácter a carácter en tokens y correcciones."""
    res = preprocesar(texto)
    for tok in res.tokens:
        assert 0 <= tok.start_char < tok.end_char <= len(texto)
        assert texto[tok.start_char : tok.end_char] == tok.texto_original
    for corr in res.correcciones:
        assert 0 <= corr.start_char < corr.end_char <= len(texto)
        assert texto[corr.start_char : corr.end_char] == corr.original
        assert 0.0 <= corr.confianza <= 1.0


def test_frase_maestra_obligatoria() -> None:
    """Valida la frase real obligatoria del criterio de aceptación y sus offsets."""
    frase = (
        "no me duele la cabeza , pero si tengo mucha fiebre y el "
        "corazon pero no me duele el pechi sino adentro"
    )
    res = preprocesar(frase)

    esperado = (
        "no me duele la cabeza, pero si tengo mucha fiebre y el "
        "corazón pero no me duele el pecho sino adentro"
    )
    assert res.texto_normalizado == esperado
    assert res.texto_sin_tildes == (
        "no me duele la cabeza, pero si tengo mucha fiebre y el "
        "corazon pero no me duele el pecho sino adentro"
    )

    _verificar_offsets_exactos(frase)

    mapa_correcciones = {c.original: c for c in res.correcciones}
    assert "corazon" in mapa_correcciones
    assert mapa_correcciones["corazon"].correccion == "corazón"
    assert "pechi" in mapa_correcciones
    assert mapa_correcciones["pechi"].correccion == "pecho"


def test_equivalencia_sin_tildes_preserva_enie() -> None:
    """Verifica que `corazon` equivalga a `corazón` sin degradar la `ñ`."""
    assert equivalen_sin_tildes("corazon", "corazón")
    assert equivalen_sin_tildes("CORAZÓN", "corazon")
    assert equivalen_sin_tildes("maréo", "mareo")
    assert equivalen_sin_tildes("vómito", "vomito")

    # La ñ en español NO es una tilde eliminable
    assert quitar_tildes("daño") == "daño"
    assert not equivalen_sin_tildes("daño", "dano")
    assert not equivalen_sin_tildes("año", "ano")


def test_unicode_nfd_descompuesto_conserva_offsets_originales() -> None:
    """Garantiza que strings en NFD (macOS/iOS) mantengan offsets exactos sobre el input."""
    texto_nfd = unicodedata.normalize("NFD", "Tengo vómito y dolor en el corazón")
    assert len(texto_nfd) > len("Tengo vómito y dolor en el corazón")

    res = preprocesar(texto_nfd)
    assert res.texto_normalizado == "tengo vómito y dolor en el corazón"
    _verificar_offsets_exactos(texto_nfd)


# ---------------------------------------------------------------------------
# 55 frases ruidosas realistas (>= 50 exigidas)
# ---------------------------------------------------------------------------

FRASES_RUIDOSAS: list[tuple[str, list[str]]] = [
    # Casos obligatorios explícitos
    ("me duele el pechi bastante", ["me", "duele", "el", "pecho", "bastante"]),
    ("tengo mucha fibre desde anoche", ["tengo", "mucha", "fiebre", "desde", "anoche"]),
    ("siento ajogo cuando camino", ["siento", "ahogo", "cuando", "camino"]),
    ("tengo un dolol fuerte", ["tengo", "un", "dolor", "fuerte"]),
    ("me duele la kabeza horrible", ["me", "duele", "la", "cabeza", "horrible"]),
    ("me duele la kbza todo el dia", ["me", "duele", "la", "cabeza", "todo", "el", "dia"]),
    ("tengo maréo al levantarme", ["tengo", "mareo", "al", "levantarme"]),
    ("siento mareo constante", ["siento", "mareo", "constante"]),
    ("tuve bomito tres veces", ["tuve", "vómito", "tres", "veces"]),
    ("no puedo rrespirar bien", ["no", "puedo", "respirar", "bien"]),
    ("me cuesta respiar profundo", ["me", "cuesta", "respirar", "profundo"]),
    ("casi no puedo rspirar", ["casi", "no", "puedo", "respirar"]),
    ("no puedo repirar nada", ["no", "puedo", "respirar", "nada"]),
    ("dificultad para rezpirar", ["dificultad", "para", "respirar"]),
    # Repeticiones exageradas
    ("tengo dolooor en la espalda", ["tengo", "dolor", "en", "la", "espalda"]),
    ("me duele muuucho la barriga", ["me", "duele", "mucho", "la", "barriga"]),
    ("tengo fieeebre muy alta", ["tengo", "fiebre", "muy", "alta"]),
    ("siento mareooo fuerte", ["siento", "mareo", "fuerte"]),
    ("estoy con tozzz seca", ["estoy", "con", "tos", "seca"]),
    ("dolor inssoportable en el pechoo", ["dolor", "insoportable", "en", "el", "pecho"]),
    # Abreviaturas de mensajería
    ("creo q tengo fiebre", ["creo", "que", "tengo", "fiebre"]),
    ("ayuda xq me ahogo", ["ayuda", "porque", "me", "ahogo"]),
    ("vengo pq tengo dolor d pecho", ["vengo", "porque", "tengo", "dolor", "de", "pecho"]),
    ("tengo tos y tb fiebre", ["tengo", "tos", "y", "también", "fiebre"]),
    ("me duele la espalda y tmb el cuello", ["me", "duele", "la", "espalda", "y", "también"]),
    ("dolor x el lado dl corazon", ["dolor", "por", "el", "lado", "del", "corazón"]),
    ("siento k no me entra el haire", ["siento", "que", "no", "me", "entra", "el", "aire"]),
    ("xfa dr tengo urg x dolor torax", ["por favor", "doctor", "urgencia", "por", "tórax"]),
    ("hace 3 hrs aprox tengo dlr", ["hace", "3", "horas", "aproximadamente", "dolor"]),
    # Sin tildes y mayúsculas caóticas
    ("ME DUELE EL CORAZON Y EL ESTOMAGO", ["me", "duele", "el", "corazón", "y", "el", "estómago"]),
    ("TENGO NAUSEAS Y VOMITO", ["tengo", "náuseas", "y", "vómito"]),
    ("Sufro de VERTIGO y ESCALOFRIOS", ["vértigo", "escalofríos"]),
    ("presenta OPRESION en el TORAX", ["opresión", "tórax"]),
    ("tiene PARALISIS y CONFUSION", ["parálisis", "confusión"]),
    ("ardor y PICAZON con HINCHAZON", ["ardor", "picazón", "hinchazón"]),
    # Emojis clínicos traducibles y emojis decorativos eliminables
    ("hola tengo 🤒 desde temprano", ["hola", "tengo", "fiebre", "desde", "temprano"]),
    ("estoy con 🤮 y 🤢 toda la noche", ["estoy", "con", "vómito", "y", "náuseas"]),
    ("me dio 🤕 fuerte y 🥶", ["dolor de cabeza", "fuerte", "escalofríos"]),
    ("siento 💔 y 😮‍💨 al caminar", ["dolor en el corazón", "falta de aire"]),
    ("le salio 🩸 por la naris 🚀🍕", ["sangre", "por", "la", "nariz"]),
    ("tengo 😵‍💫 y dolor en 🫁 🎉", ["mareo", "dolor", "en", "pulmones"]),
    ("tomo muchas 💊 necesitamos 🚑", ["pastillas", "emergencia"]),
    # Correcciones fuzzy genuinas de rapidfuzz (no listadas literalmente en errores_directos)
    ("tengo kalentura muy fuerte", ["tengo", "calentura", "muy", "fuerte"]),
    ("le dieron konvulsiones anoche", ["convulsiones", "anoche"]),
    ("siento una punzadaa o punsada", ["punzada"]),
    ("tengo sangrrado abundante", ["tengo", "sangrado", "abundante"]),
    ("dolor en las articulasiones", ["dolor", "en", "las", "articulaciones"]),
    ("mucha dificulta en la respirasion", ["respiración"]),
    ("me duele la gargantaa al tragar", ["garganta"]),
    ("estoy con estrenimiento hace dias", ["estreñimiento"]),
    ("me dio soroxe en el viaje", ["soroche"]),
    # Regionalismos peruanos/andinos y dictado por voz sin puntuación
    (
        "hola doctor no tengo puntos ni comas pero me hinca el pechi tengo mucha fievre "
        "y ganas de arrojar desde la manana",
        ["me", "hinca", "el", "pecho", "tengo", "mucha", "fiebre", "arrojar"],
    ),
    (
        "mi mama se quedo inconciente tuvo un desmallo y ahora tiene la voca chueca",
        ["mama", "inconsciente", "desmayo", "boca", "chueca"],
    ),
    (
        "tengo 39,4 d fievre cueyo rigido y manchas en la piel",
        ["39.4", "de", "fiebre", "cuello", "rígido", "manchas", "piel"],
    ),
    (
        "se le hincharon los lavios x alergia y siente aogo!!!",
        ["labios", "por", "alergia", "ahogo", "!"],
    ),
]


@pytest.mark.parametrize(("frase", "fragmentos_esperados"), FRASES_RUIDOSAS)
def test_55_frases_ruidosas(frase: str, fragmentos_esperados: list[str]) -> None:
    """Valida normalización y offsets exactos sobre 55 frases ruidosas variadas."""
    assert len(FRASES_RUIDOSAS) >= 50
    res = preprocesar(frase)
    _verificar_offsets_exactos(frase)

    for esperado in fragmentos_esperados:
        assert esperado in res.texto_normalizado, (
            f"Se esperaba '{esperado}' en '{res.texto_normalizado}' (original: '{frase}')"
        )

    # Emojis decorativos eliminados no deben quedar en el texto normalizado
    for emoji_basura in ("🚀", "🍕", "🎉"):
        assert emoji_basura not in res.texto_normalizado


# ---------------------------------------------------------------------------
# 25 frases con palabras válidas del español que NO deben sobrecorregirse
# ---------------------------------------------------------------------------

FRASES_NO_SOBRECORREGIR: list[tuple[str, str, str]] = [
    ("tengo pecas en los hombros desde niño", "pecas", "pecho"),
    ("me salió una peca nueva en el brazo", "peca", "pecho"),
    ("estaba pintando el techo de mi cuarto", "techo", "pecho"),
    ("de hecho hoy me siento bastante tranquilo", "hecho", "pecho"),
    ("dormí ocho horas seguidas anoche", "ocho", "pecho"),
    ("vimos una liebre corriendo en el campo", "liebre", "fiebre"),
    ("como bastante fibra y avena en el desayuno", "fibra", "fiebre"),
    ("hoy estoy libre toda la tarde", "libre", "fiebre"),
    ("tengo mucha hambre después del trabajo", "hambre", "fiebre"),
    ("qué bonito día hace hoy en la ciudad", "bonito", "vómito"),
    ("mi hija tiene una sonrisa muy bonita", "bonita", "vómito"),
    ("el color de la pared es blanco", "color", "dolor"),
    ("hace bastante calor este verano", "calor", "dolor"),
    ("sentí un olor fuerte a comida", "olor", "dolor"),
    ("la marea estaba alta en la playa", "marea", "mareo"),
    ("salí a dar un paseo corto al parque", "paseo", "mareo"),
    ("revisé mi correo temprano en la mañana", "correo", "mareo"),
    ("cuando hago ejercicio sudo normal", "hago", "ahogo"),
    ("fui al lago con mi familia el domingo", "lago", "ahogo"),
    ("hoy hice el pago de la consulta", "pago", "ahogo"),
    ("le di un abrazo fuerte a mi abuelo", "abrazo", "brazo"),
    ("me resbalé en el suelo mojado del patio", "suelo", "cuello"),
    ("tomé té con miel antes de acostarme", "miel", "piel"),
    ("tomé un plato de sopa caliente", "sopa", "boca"),
    ("me gusta leer y creer que todo saldrá bien", "leer", "fiebre"),
]


@pytest.mark.parametrize(
    ("frase", "palabra_valida", "falso_sintoma_prohibido"),
    FRASES_NO_SOBRECORREGIR,
)
def test_25_frases_sin_sobrecorreccion(
    frase: str,
    palabra_valida: str,
    falso_sintoma_prohibido: str,
) -> None:
    """Garantiza que palabras válidas cotidianas jamás se conviertan en síntomas."""
    assert len(FRASES_NO_SOBRECORREGIR) >= 20
    res = preprocesar(frase)
    _verificar_offsets_exactos(frase)

    tokens_norm = [t.texto_normalizado for t in res.tokens]
    assert palabra_valida in tokens_norm, (
        f"La palabra válida '{palabra_valida}' fue alterada en: {res.texto_normalizado}"
    )
    assert falso_sintoma_prohibido not in tokens_norm, (
        f"Sobrecorrección prohibida: '{palabra_valida}' derivó en '{falso_sintoma_prohibido}'"
    )
    assert res.correcciones == [], (
        f"No debía aplicarse ninguna corrección a '{frase}', pero hubo: {res.correcciones}"
    )


def test_cero_sobrecorrecciones_en_toda_la_lista_protegida() -> None:
    """Verifica que el 100 % de las palabras de `palabras_protegidas` queden intactas."""
    base = cargar_base_conocimiento()
    lista_protegida = base.preprocesamiento_doc.palabras_protegidas
    assert len(lista_protegida) >= 200

    sobrecorrecciones: list[tuple[str, str]] = []
    for palabra in lista_protegida:
        esperada = unicodedata.normalize("NFC", palabra.strip().lower())
        res = preprocesar(palabra)
        if res.texto_normalizado != esperada or res.correcciones:
            sobrecorrecciones.append((palabra, res.texto_normalizado))

    assert sobrecorrecciones == [], f"Sobrecorrecciones detectadas: {sobrecorrecciones}"


def test_logs_sistema_no_filtran_pii_ni_texto_usuario(caplog: pytest.LogCaptureFixture) -> None:
    """Verifica cumplimiento de Regla 7: cero PII o texto del usuario en logs."""
    mensaje_sensible = "Soy Carlos Quispe DNI 44881122 cel 999888777 y me duele el pechi"
    with caplog.at_level(logging.DEBUG, logger="triaje.preprocesamiento"):
        res = preprocesar(mensaje_sensible)

    assert "pecho" in res.texto_normalizado
    volcado_logs = " ".join(r.getMessage() for r in caplog.records)
    for dato_sensible in ("Carlos", "Quispe", "44881122", "999888777", "pechi", "pecho"):
        assert dato_sensible not in volcado_logs


@settings(max_examples=60)
@given(texto=st.text(min_size=0, max_size=140))
def test_propiedad_hypothesis_trazabilidad_offsets_universal(texto: str) -> None:
    """Propiedad universal: ningún input Unicode rompe el preprocesador ni desalinea offsets."""
    res = preprocesar(texto)
    assert res.texto_original == texto
    _verificar_offsets_exactos(texto)
