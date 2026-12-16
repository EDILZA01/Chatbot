import json
from collections import Counter

from scripts.evaluar import (
    _leer_casos,
    _validar_cobertura_banderas,
    ejecutar,
)
from scripts.ruido import _OPERACIONES, aplicar_ruido

from triaje.config_loader import cargar_base_conocimiento


def test_corpus_split_is_60_40_and_test_split_is_frozen():
    filas = _leer_casos()
    conteo = Counter(fila["split"] for fila in filas)

    assert len(filas) == 300
    assert conteo == {"desarrollo": 180, "prueba": 120}
    assert {fila["split"] for fila in filas if fila["id"].startswith("EX_")} == {"desarrollo"}


def test_each_red_flag_has_three_distinct_positive_test_forms():
    filas = _leer_casos()
    base = cargar_base_conocimiento()
    _validar_cobertura_banderas(filas, base)

    pruebas_positivas = [
        fila
        for fila in filas
        if fila["split"] == "prueba" and fila["categoria"] == "bandera_roja_afirmada"
    ]
    assert len(pruebas_positivas) == 3 * len(base.banderas_rojas)


def test_noise_is_reproducible_and_exercises_every_operation():
    filas = _leer_casos()
    operaciones_aplicadas = set()

    for fila in filas:
        primero = aplicar_ruido(fila["texto"], caso_id=fila["id"])
        segundo = aplicar_ruido(fila["texto"], caso_id=fila["id"])
        assert primero == segundo
        operaciones_aplicadas.update(primero.operaciones)

    assert operaciones_aplicadas == set(_OPERACIONES)


def test_development_emergency_recall_is_perfect_clean_and_noisy():
    resultados = ejecutar(split="desarrollo")

    assert resultados["desarrollo:limpio"]["emergency"]["recall"] == 1
    assert resultados["desarrollo:limpio"]["emergency"]["fn"] == 0
    assert resultados["desarrollo:ruidoso"]["emergency"]["recall"] == 1
    assert resultados["desarrollo:ruidoso"]["emergency"]["fn"] == 0


def test_expected_mentions_are_valid_json_for_every_case():
    for fila in _leer_casos():
        menciones = json.loads(fila["menciones_esperadas"])
        assert all(set(mencion) == {"concepto", "asercion"} for mencion in menciones)
