"""Pruebas de contrato, seguridad y privacidad de la API."""

from __future__ import annotations

import logging

import pytest
from app.main import create_app
from fastapi.testclient import TestClient

from triaje.config_loader import BaseConocimientoTriaje, cargar_base_conocimiento
from triaje.gestor_dialogo import GestorDialogo
from triaje.motor_riesgo import NivelRiesgo

BASE = cargar_base_conocimiento()


def _client(
    *,
    base: BaseConocimientoTriaje = BASE,
    rate_limit_requests: int = 30,
    rate_limit_window_seconds: int = 60,
) -> TestClient:
    gestor = GestorDialogo(base=base, usar_semantica=False)
    return TestClient(
        create_app(
            base=base,
            gestor=gestor,
            rate_limit_requests=rate_limit_requests,
            rate_limit_window_seconds=rate_limit_window_seconds,
        )
    )


def test_flujo_emergencia_incluye_telefonos_y_no_acepta_mas_turnos() -> None:
    with _client() as client:
        response = client.post("/chat", json={"mensaje": "me duele el pecho"})

        assert response.status_code == 200
        data = response.json()
        assert data["nivel"] == NivelRiesgo.EMERGENCIA.value
        assert data["alerta"] is True
        assert data["finalizado"] is True
        assert {telefono["numero"] for telefono in data["telefonos"]} >= {"106", "116"}
        after_emergency = client.post(
            "/chat",
            json={"session_id": data["session_id"], "mensaje": "sí"},
        )
        assert after_emergency.status_code == 200
        assert after_emergency.json()["turnos"] == data["turnos"]


def test_frase_integral_llega_a_emergencia_a_traves_de_la_api() -> None:
    frase = (
        "no me duele la cabeza, pero sí tengo mucha fiebre y el corazón "
        "pero no me duele el pechi sino adentro"
    )
    with _client() as client:
        response = client.post("/chat", json={"mensaje": frase})

    assert response.status_code == 200
    data = response.json()
    assert data["nivel"] == NivelRiesgo.EMERGENCIA.value
    assert data["alerta"] is True
    assert "fiebre" in data["respuesta"].casefold()
    assert "106" in {telefono["numero"] for telefono in data["telefonos"]}


def test_flujo_leve_admite_respuestas_cortas_hasta_orientacion_final() -> None:
    with _client() as client:
        first = client.post("/chat", json={"mensaje": "tengo tos"}).json()
        second = client.post(
            "/chat",
            json={"session_id": first["session_id"], "mensaje": "desde ayer"},
        ).json()
        third = client.post(
            "/chat",
            json={"session_id": first["session_id"], "mensaje": "un poco"},
        ).json()
        fourth = client.post(
            "/chat",
            json={"session_id": first["session_id"], "mensaje": "no"},
        )

        assert second["finalizado"] is False
        assert third["finalizado"] is False
        assert fourth.status_code == 200
        assert fourth.json()["nivel"] == NivelRiesgo.LEVE.value
        assert fourth.json()["finalizado"] is False
        assert "no constituye un diagnóstico" in fourth.json()["respuesta"].casefold()
        additional = client.post(
            "/chat",
            json={
                "session_id": first["session_id"],
                "mensaje": "ahora también me duele el pecho",
            },
        )

        assert additional.status_code == 200
        assert additional.json()["nivel"] == NivelRiesgo.EMERGENCIA.value
        assert additional.json()["alerta"] is True
        assert additional.json()["finalizado"] is True


def test_reset_inicia_una_sesion_nueva_y_no_reutiliza_el_id_anterior() -> None:
    with _client() as client:
        previous = client.post("/chat", json={"mensaje": "tengo tos"}).json()
        renewed = client.post("/reset", json={"session_id": previous["session_id"]})

        assert renewed.status_code == 200
        assert renewed.json()["session_id"] != previous["session_id"]
        assert renewed.json()["turnos"] == 0


def test_rechazo_sin_sintomas_no_evalua_riesgo_y_la_sesion_sigue_disponible() -> None:
    with _client() as client:
        rechazo = client.post("/chat", json={"mensaje": "no quiero"}).json()
        despues = client.post(
            "/chat",
            json={"session_id": rechazo["session_id"], "mensaje": "tengo tos"},
        ).json()

    assert rechazo["nivel"] is None
    assert rechazo["alerta"] is False
    assert rechazo["finalizado"] is False
    assert "respeto tu espacio" in rechazo["respuesta"]
    assert "ORIENTACIÓN LEVE" not in rechazo["respuesta"]
    assert despues["nivel"] == NivelRiesgo.LEVE.value
    assert "Desde cuándo" in despues["respuesta"]


@pytest.mark.parametrize(
    ("payload", "status"),
    [
        ({"mensaje": ""}, 422),
        ({"mensaje": "   "}, 422),
        ({"mensaje": "x" * 1001}, 422),
        ({"mensaje": "tos", "unexpected": "field"}, 422),
    ],
)
def test_validacion_de_entrada_no_refleja_texto_usuario(
    payload: dict[str, str],
    status: int,
) -> None:
    with _client() as client:
        response = client.post("/chat", json=payload)

    assert response.status_code == status
    assert "x" * 80 not in response.text


def test_rate_limit_por_ip_responde_429() -> None:
    with _client(rate_limit_requests=1) as client:
        assert client.post("/chat", json={"mensaje": "tengo tos"}).status_code == 200
        limited = client.post("/chat", json={"mensaje": "desde ayer"})

    assert limited.status_code == 429
    assert limited.headers["retry-after"] == "60"


def test_cabeceras_de_seguridad_y_archivos_estaticos() -> None:
    with _client() as client:
        response = client.get("/")
        script = client.get("/static/chat.js")

    assert response.status_code == 200
    assert script.status_code == 200
    assert response.headers["content-security-policy"].find("default-src 'self'") == 0
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert "innerHTML" not in script.text
    assert "textContent" in script.text
    assert 'setAttribute("role", "alert")' in script.text
    assert "Puedes responder o añadir más información" in script.text
    assert 'input.addEventListener("keydown"' in script.text
    assert 'event.key !== "Enter"' in script.text
    assert "event.shiftKey" in script.text
    assert "event.isComposing" in script.text
    assert "form.requestSubmit()" in script.text


def test_debug_desactivado_no_expone_la_ruta() -> None:
    with _client() as client:
        response = client.get("/debug", params={"session_id": "no-existe"})
    assert response.status_code == 404


def test_debug_habilitado_devuelve_estado_saneado_sin_transcripcion() -> None:
    debug_base = BASE.model_copy(
        update={"config_doc": BASE.config_doc.model_copy(update={"debug": True})}
    )
    gestor = GestorDialogo(base=debug_base, usar_semantica=False)
    with TestClient(create_app(base=debug_base, gestor=gestor)) as client:
        chat = client.post("/chat", json={"mensaje": "me duele el pecho"})
        session_id = chat.json()["session_id"]
        response = client.get("/debug", params={"session_id": session_id})

    assert response.status_code == 200
    data = response.json()
    assert data["menciones"]
    assert data["aserciones"]
    assert "me duele el pecho" not in response.text


def test_cors_solo_permite_el_origen_configurado() -> None:
    with TestClient(create_app(base=BASE, cors_origins=["https://orientacion.example"])) as client:
        allowed = client.options(
            "/chat",
            headers={
                "Origin": "https://orientacion.example",
                "Access-Control-Request-Method": "POST",
            },
        )
        denied = client.options(
            "/chat",
            headers={
                "Origin": "https://otro.example",
                "Access-Control-Request-Method": "POST",
            },
        )

    assert allowed.headers.get("access-control-allow-origin") == "https://orientacion.example"
    assert denied.headers.get("access-control-allow-origin") is None


def test_logs_no_incluyen_el_texto_clinico(caplog: pytest.LogCaptureFixture) -> None:
    texto = "me duele el pecho, dato privado único"
    caplog.set_level(logging.INFO, logger="triaje.api")
    with _client() as client:
        client.post("/chat", json={"mensaje": texto})

    assert texto not in caplog.text
    assert "dato privado único" not in caplog.text
