"""Pruebas unitarias para el intérprete Gemini NLU y su filtro anti-alucinaciones."""

from __future__ import annotations

import pytest

from triaje import gemini_nlu
from triaje.asercion import EstadoAsercion
from triaje.config_loader import cargar_base_conocimiento

BASE = cargar_base_conocimiento()


def test_sin_api_key_devuelve_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert gemini_nlu.interpretar_con_gemini("estoy sangrando mucho", BASE) is None


def test_filtra_ids_alucinados_y_conserva_validos(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "clave-de-prueba")
    respuesta_falsa = (
        '{"intencion":"sintoma","conceptos":['
        '{"concepto":"BR_04_SANGRADO_GRAVE","asercion":"PRESENTE","sujeto":"usuario"},'
        '{"concepto":"ID_INVENTADO_POR_LLM","asercion":"PRESENTE","sujeto":"usuario"}'
        '],"emergencia_no_catalogada":false}'
    )
    monkeypatch.setattr(gemini_nlu, "_llamar_gemini_api", lambda *_args: respuesta_falsa)

    resultado = gemini_nlu.interpretar_con_gemini("estoy sangrando mucho me atropellaron", BASE)
    assert resultado is not None
    assert resultado.intencion == "sintoma"
    assert [m.concepto for m in resultado.menciones] == ["BR_04_SANGRADO_GRAVE"]
    assert resultado.menciones[0].asercion == EstadoAsercion.PRESENTE
    assert resultado.menciones[0].capa == "semantica"


def test_json_invalido_devuelve_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "clave-de-prueba")
    monkeypatch.setattr(gemini_nlu, "_llamar_gemini_api", lambda *_args: "no es json")
    assert gemini_nlu.interpretar_con_gemini("me duele el pie", BASE) is None


def test_clasifica_fuera_de_dominio_vitalcor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "clave-de-prueba")
    respuesta_falsa = (
        '{"intencion":"consulta_clinica","conceptos":[],'
        '"emergencia_no_catalogada":false,"fuera_de_dominio":true,'
        '"area_excluida":"traumatologia","consulta_informativa":null,'
        '"es_menor_o_gestante":null}'
    )
    monkeypatch.setattr(gemini_nlu, "_llamar_gemini_api", lambda *_args: respuesta_falsa)

    resultado = gemini_nlu.interpretar_con_gemini("me duele el pie al caminar", BASE)
    assert resultado is not None
    assert resultado.fuera_de_dominio is True
    assert resultado.area_excluida == "traumatologia"


def test_clinica_vitalcor_cargada_en_base() -> None:
    assert BASE.clinica_doc is not None
    assert BASE.clinica_doc.clinica.nombre_comercial == "VitalCor"
    assert "traumatologia" in BASE.clinica_doc.exclusiones


def test_respuesta_conversacional_acotada_y_filtro_antidosis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "clave-de-prueba")
    ok_json = (
        '{"intencion":"presentacion","conceptos":[],"emergencia_no_catalogada":false,'
        '"fuera_de_dominio":false,"area_excluida":null,"consulta_informativa":null,'
        '"es_menor_o_gestante":null,'
        '"respuesta_conversacional":"¡Mucho gusto, Edilza! Estoy aquí para apoyarte en VitalCor. '
        '¿Qué molestia o síntoma tienes hoy?"}'
    )
    monkeypatch.setattr(gemini_nlu, "_llamar_gemini_api", lambda *_args: ok_json)
    res_ok = gemini_nlu.interpretar_con_gemini("me llamo edilza", BASE)
    assert res_ok is not None
    assert res_ok.respuesta_conversacional is not None
    assert "Edilza" in res_ok.respuesta_conversacional

    bad_json = (
        '{"intencion":"no_entendido","conceptos":[],"emergencia_no_catalogada":false,'
        '"fuera_de_dominio":false,"area_excluida":null,"consulta_informativa":null,'
        '"es_menor_o_gestante":null,'
        '"respuesta_conversacional":"Toma 500 mg de paracetamol y cuesta S/ 80."}'
    )
    monkeypatch.setattr(gemini_nlu, "_llamar_gemini_api", lambda *_args: bad_json)
    res_bad = gemini_nlu.interpretar_con_gemini("me siento raro", BASE)
    assert res_bad is not None
    assert res_bad.respuesta_conversacional is None
