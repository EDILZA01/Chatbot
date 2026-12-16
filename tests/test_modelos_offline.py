"""Pruebas de carga y funcionamiento 100 % offline de los modelos NLP locales."""

from __future__ import annotations

import socket
from typing import Any

import pytest
from scripts.descargar_modelos import (
    MANIFEST_PATH,
    SPACY_LOCAL_DIR,
    ST_LOCAL_DIR,
    verificar_carga_offline,
)


def test_modelos_locales_existen_y_cargan_sin_red(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bloquea sockets de red y verifica que spaCy y Sentence-Transformers funcionen offline."""
    assert (SPACY_LOCAL_DIR / "meta.json").exists(), (
        f"No existe el modelo local de spaCy en {SPACY_LOCAL_DIR}. "
        "Ejecute `make install` antes de correr los tests."
    )
    assert (ST_LOCAL_DIR / "modules.json").exists(), (
        f"No existe el modelo local de Sentence-Transformers en {ST_LOCAL_DIR}. "
        "Ejecute `make install` antes de correr los tests."
    )
    assert MANIFEST_PATH.exists(), "Falta el manifiesto de verificación offline en models/."

    def _bloquear_conexion_red(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("Acceso a internet bloqueado deliberadamente por prueba offline.")

    monkeypatch.setattr(socket.socket, "connect", _bloquear_conexion_red)
    monkeypatch.setattr(socket, "create_connection", _bloquear_conexion_red)

    resultado = verificar_carga_offline()
    assert resultado["offline_verified"] is True

    info_spacy = resultado["spacy"]
    assert isinstance(info_spacy, dict)
    assert int(info_spacy["tokens_check"]) > 0

    info_st = resultado["sentence_transformers"]
    assert isinstance(info_st, dict)
    assert int(info_st["embedding_dim"]) == 384
