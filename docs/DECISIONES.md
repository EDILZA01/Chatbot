# Registro de Decisiones de Diseño (ADR)

Este documento registra y justifica las decisiones técnicas, lingüísticas y de seguridad adoptadas en cada fase del proyecto.

---

## Fase 1 — Entorno Reproducible, Modo Offline y Base de Conocimiento Auditada

### ADR-001: Compatibilidad Dual Python 3.11 (Servidor/Docker) y Python 3.13 (Desarrollo Windows)
- **Contexto:** La especificación fija Python 3.11 como estándar objetivo de producción (`Dockerfile` con `python:3.11-slim`), mientras que la estación de desarrollo local Windows dispone únicamente de Python 3.13.13 sin compilador C++ nativo.
- **Decisión:** Se exige sintaxis y tipado 100 % compatibles con Python 3.11 (`target-version = "py311"` en `ruff` y `black`, `requires-python = ">=3.11,<3.14"`), fijando en `requirements.txt` versiones exactas (`==`) que cuentan con *wheels* precompilados tanto para `cp311-manylinux` como para `cp313-win_amd64`.
- **Justificación:** Evita fallos de compilación de extensiones Cython (`spacy`, `thinc`, `blis`, `pydantic-core`, `torch`) en Windows y garantiza paridad exacta con el contenedor Linux Python 3.11 de despliegue.

### ADR-002: Paridad Multiplataforma de `make` (`Makefile` + `make.bat`)
- **Contexto:** GNU `make` está presente en servidores Linux pero no viene instalado por defecto en Windows PowerShell.
- **Decisión:** Mantener un `Makefile` POSIX estándar en la raíz junto con un script espejo `make.bat` que expone los mismos objetivos (`install`, `test`, `lint`, `format`, `run`, `eval`).
- **Justificación:** Cumple el requisito de un único comando reproducible sin obligar a instalar herramientas externas en Windows ni romper el flujo estándar en Linux.

### ADR-003: Persistencia Local Determinista de Modelos NLP (`models/`) y Bloqueo Offline
- **Contexto:** `sentence-transformers` y `huggingface_hub` suelen consultar metadatos remotos mediante peticiones HTTP `HEAD` incluso cuando existe caché en el perfil del usuario, lo que provoca errores o fugas de metadatos al desconectar internet.
- **Decisión:** `scripts/descargar_modelos.py` descarga y persiste ambos modelos dentro de `models/es_core_news_md` y `models/paraphrase-multilingual-MiniLM-L12-v2`, verifica en el acto su carga con `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` y `local_files_only=True`, y genera `models/manifest.json`. `make test`, `make run`, `make eval` y `Dockerfile` fuerzan estas variables de entorno.
- **Justificación:** Garantiza cumplimiento verificable de la Regla 4 (ejecución sin internet ni APIs externas).

### ADR-004: Separación Estricta de Léxicos y Validación Cruzada en Pydantic (`config_loader.py`)
- **Contexto:** Si un mismo término o variante coloquial aparece simultáneamente en `banderas_rojas.yaml` y `sintomas.yaml`, el motor determinista enfrentaría ambigüedad estructural o silenciamiento accidental de una alerta.
- **Decisión:**
  1. Todas las entradas clínicas aceptan `snomed_code` opcional para trazabilidad terminológica estándar.
  2. Se incorporan regionalismos del español peruano y andino (*"me hinca"*, *"soroche"*, *"arrojar"*, *"fatiga"*, *"se me cierra el pecho"*, *"boca chueca"*, *"privado"*) y errores ortográficos frecuentes de teclado/fonética (*"pechi"*, *"corason"*, *"respirasion"*, *"desmallo"*).
  3. `config_loader.py` normaliza espacios y mayúsculas para detectar colisiones léxicas cruzadas entre banderas rojas y síntomas no críticos, IDs repetidos y referencias huérfanas hacia `partes_cuerpo.yaml`, emitiendo mensajes claros en español.
- **Justificación:** Desplaza la detección de errores humanos en YAML al momento de carga (*fail-fast*), antes de atender a cualquier usuario.
