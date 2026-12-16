"""Pruebas exhaustivas de carga y validación de `/config` (`config_loader.py`)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from triaje.config_loader import (
    DEFAULT_CONFIG_DIR,
    ErrorConfiguracionTriaje,
    cargar_base_conocimiento,
)


@pytest.fixture()
def temp_config_dir(tmp_path: Path) -> Path:
    """Crea una copia aislada de `/config` para mutaciones en pruebas."""
    destino = tmp_path / "config"
    shutil.copytree(DEFAULT_CONFIG_DIR, destino)
    return destino


def test_carga_configuracion_produccion_exitosa() -> None:
    """Verifica que todos los YAML reales de `/config` carguen y cumplan invariantes."""
    base = cargar_base_conocimiento(DEFAULT_CONFIG_DIR)

    assert len(base.banderas_rojas) >= 12
    assert len(base.banderas_rojas) == 13
    assert len(base.sintomas) == 30
    assert len(base.partes_cuerpo) >= 15

    # Teléfonos de emergencia de Perú configurados
    tels = base.config_doc.telefonos_emergencia
    assert tels.pais == "Perú"
    assert tels.samu.numero == "106"
    assert tels.bomberos.numero == "116"
    assert tels.minsa_salud.numero == "113"
    assert tels.policia.numero == "105"

    # Presencia de snomed_code y léxico coloquial peruano/andino requerido
    codigos_snomed = [b.snomed_code for b in base.banderas_rojas if b.snomed_code]
    assert len(codigos_snomed) == len(base.banderas_rojas)

    corpus_completo = " | ".join(
        [
            *(expr for b in base.banderas_rojas for expr in b.todas_las_expresiones()),
            *(expr for s in base.sintomas for expr in s.todas_las_expresiones()),
        ]
    ).casefold()
    for regionalismo in ("me hinca", "soroche", "arrojar", "fatiga", "pechi"):
        assert regionalismo in corpus_completo, f"Falta regionalismo/variante: {regionalismo}"


def test_detecta_archivo_faltante(temp_config_dir: Path) -> None:
    """Verifica error claro cuando falta uno de los archivos YAML requeridos."""
    (temp_config_dir / "modificadores.yaml").unlink()

    with pytest.raises(ErrorConfiguracionTriaje, match="Archivo de configuración faltante"):
        cargar_base_conocimiento(temp_config_dir)


def test_detecta_yaml_mal_formado(temp_config_dir: Path) -> None:
    """Verifica reporte claro de línea y columna ante sintaxis YAML corrupta."""
    archivo = temp_config_dir / "config.yaml"
    archivo.write_text("version: '1.0'\nsistema:\n  nombre: [sin_cerrar\n", encoding="utf-8")

    with pytest.raises(ErrorConfiguracionTriaje, match="YAML mal formado en 'config.yaml'"):
        cargar_base_conocimiento(temp_config_dir)


def test_detecta_campo_obligatorio_faltante(temp_config_dir: Path) -> None:
    """Verifica error legible cuando falta un campo obligatorio en una bandera roja."""
    ruta = temp_config_dir / "banderas_rojas.yaml"
    datos = yaml.safe_load(ruta.read_text(encoding="utf-8"))
    del datos["banderas_rojas"][0]["confianza_minima"]
    ruta.write_text(yaml.safe_dump(datos, allow_unicode=True), encoding="utf-8")

    with pytest.raises(
        ErrorConfiguracionTriaje,
        match="Falta el campo obligatorio.*confianza_minima",
    ):
        cargar_base_conocimiento(temp_config_dir)


def test_detecta_campo_desconocido_extra(temp_config_dir: Path) -> None:
    """Verifica rechazo de claves mal escritas (`extra='forbid'`)."""
    ruta = temp_config_dir / "sintomas.yaml"
    datos = yaml.safe_load(ruta.read_text(encoding="utf-8"))
    datos["sintomas"][0]["peso_riezgo_mal_escrito"] = 0.5
    ruta.write_text(yaml.safe_dump(datos, allow_unicode=True), encoding="utf-8")

    with pytest.raises(
        ErrorConfiguracionTriaje,
        match="Campo desconocido no permitido.*peso_riezgo_mal_escrito",
    ):
        cargar_base_conocimiento(temp_config_dir)


def test_detecta_id_duplicado_en_banderas(temp_config_dir: Path) -> None:
    """Verifica rechazo de IDs repetidos dentro de `banderas_rojas.yaml`."""
    ruta = temp_config_dir / "banderas_rojas.yaml"
    datos = yaml.safe_load(ruta.read_text(encoding="utf-8"))
    datos["banderas_rojas"][1]["id"] = datos["banderas_rojas"][0]["id"]
    ruta.write_text(yaml.safe_dump(datos, allow_unicode=True), encoding="utf-8")

    with pytest.raises(ErrorConfiguracionTriaje, match="ID de bandera roja duplicado"):
        cargar_base_conocimiento(temp_config_dir)


def test_detecta_id_duplicado_entre_archivos(temp_config_dir: Path) -> None:
    """Verifica rechazo cuando un síntoma reutiliza el ID de una bandera roja."""
    ruta_br = temp_config_dir / "banderas_rojas.yaml"
    datos_br = yaml.safe_load(ruta_br.read_text(encoding="utf-8"))
    id_existente = datos_br["banderas_rojas"][0]["id"]

    ruta_s = temp_config_dir / "sintomas.yaml"
    datos_s = yaml.safe_load(ruta_s.read_text(encoding="utf-8"))
    datos_s["sintomas"][0]["id"] = id_existente
    ruta_s.write_text(yaml.safe_dump(datos_s, allow_unicode=True), encoding="utf-8")

    with pytest.raises(ErrorConfiguracionTriaje, match="ID duplicado entre archivos"):
        cargar_base_conocimiento(temp_config_dir)


def test_detecta_termino_repetido_entre_bandera_y_sintoma(temp_config_dir: Path) -> None:
    """Verifica detección de colisiones léxicas entre banderas rojas y síntomas."""
    ruta_s = temp_config_dir / "sintomas.yaml"
    datos_s = yaml.safe_load(ruta_s.read_text(encoding="utf-8"))
    datos_s["sintomas"][0]["coloquialismos"].append("  ME   HINCA EL PECHO ")
    ruta_s.write_text(yaml.safe_dump(datos_s, allow_unicode=True), encoding="utf-8")

    with pytest.raises(
        ErrorConfiguracionTriaje,
        match="Colisión léxica prohibida entre bandera roja y síntoma",
    ):
        cargar_base_conocimiento(temp_config_dir)


def test_detecta_referencia_parte_cuerpo_inexistente(temp_config_dir: Path) -> None:
    """Verifica integridad referencial cuando un síntoma apunta a anatomía inválida."""
    ruta_s = temp_config_dir / "sintomas.yaml"
    datos_s = yaml.safe_load(ruta_s.read_text(encoding="utf-8"))
    datos_s["sintomas"][0]["parte_cuerpo"] = "organo_fantasma"
    ruta_s.write_text(yaml.safe_dump(datos_s, allow_unicode=True), encoding="utf-8")

    with pytest.raises(ErrorConfiguracionTriaje, match="Referencia anatómica inválida"):
        cargar_base_conocimiento(temp_config_dir)


def test_rechaza_activar_logs_con_texto_usuario(temp_config_dir: Path) -> None:
    """Garantiza por validación estructural que la Regla 7 (sin PII en logs) no se desactive."""
    ruta_c = temp_config_dir / "config.yaml"
    datos_c = yaml.safe_load(ruta_c.read_text(encoding="utf-8"))
    datos_c["sistema"]["guardar_texto_usuario_en_logs"] = True
    ruta_c.write_text(yaml.safe_dump(datos_c, allow_unicode=True), encoding="utf-8")

    with pytest.raises(ErrorConfiguracionTriaje, match="Violación de Regla 7"):
        cargar_base_conocimiento(temp_config_dir)


@settings(
    max_examples=15,
    deadline=500,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    espacios_izq=st.integers(min_value=0, max_value=3),
    espacios_der=st.integers(min_value=0, max_value=3),
    mayusculas=st.booleans(),
)
def test_propiedad_colision_lexica_invariante_a_formato(
    temp_config_dir: Path,
    espacios_izq: int,
    espacios_der: int,
    mayusculas: bool,
) -> None:
    """Propiedad (Hypothesis): cualquier variante de mayúsculas/espacios de una bandera choca."""
    ruta_s = temp_config_dir / "sintomas.yaml"
    datos_s = yaml.safe_load(ruta_s.read_text(encoding="utf-8"))

    termino_bandera = "dolor en el pecho"
    if mayusculas:
        termino_bandera = termino_bandera.upper()
    variante = (" " * espacios_izq) + termino_bandera + (" " * espacios_der)

    datos_s["sintomas"][0]["errores_comunes"] = ["fievre", variante]
    ruta_s.write_text(yaml.safe_dump(datos_s, allow_unicode=True), encoding="utf-8")

    with pytest.raises(
        ErrorConfiguracionTriaje,
        match="Colisión léxica prohibida entre bandera roja y síntoma",
    ):
        cargar_base_conocimiento(temp_config_dir)
