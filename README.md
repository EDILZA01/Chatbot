# Asistente Conversacional de Triaje Clínico Preliminar (PLN)

> **AVISO LEGAL IMPORTANTE:** Esta herramienta es únicamente un sistema académico de **orientación preliminar** y **NUNCA sustituye la evaluación ni el diagnóstico médico profesional**. Ante cualquier duda o síntoma grave, acuda al servicio de emergencias más cercano o comuníquese con **106 (SAMU)** o **116 (Bomberos)**.

## Principios de Arquitectura y Seguridad

1. **Orientación, no diagnóstico:** Distingue entre **EMERGENCIA** y **NO EMERGENCIA** para orientar oportunamente al usuario.
2. **Motor determinista y auditable:** El nivel de riesgo lo decide exclusivamente un motor de reglas determinista alimentado por `/config`. Ningún modelo generativo puede alterar la clasificación de riesgo.
3. **Principio de prudencia:** Ante incertidumbre sintáctica o semántica, el sistema escala o solicita confirmación explícita.
4. **100 % Offline y Privado en Ejecución:** Internet solo se utiliza una vez durante `make install` para instalar dependencias y almacenar los modelos NLP en `models/`. En tiempo de ejecución opera con `HF_HUB_OFFLINE=1` y `TRANSFORMERS_OFFLINE=1`, sin claves de API y **sin registrar texto del usuario ni datos personales (PII) en logs**.
5. **Conocimiento desacoplado:** Léxicos, banderas rojas (incluyendo español peruano/andino y ruido ortográfico), síntomas, anatomía, modificadores lingüísticos, umbrales y plantillas viven en archivos YAML validados con Pydantic (`config/`).

## Estructura del Proyecto

- `config/`: Base de conocimiento clínico-lingüística y parámetros del sistema en YAML.
- `src/triaje/`: Núcleo modular de PLN, validación de configuración y motor de reglas.
- `app/`: API FastAPI e interfaz web local.
- `scripts/`: Descarga única de modelos (`descargar_modelos.py`) y evaluación reproducible.
- `tests/`: Pruebas unitarias y basadas en propiedades (`pytest` + `hypothesis`).
- `docs/DECISIONES.md`: Registro auditable de decisiones de arquitectura y PLN.
- `models/`: Caché local de modelos NLP (`es_core_news_md` y `paraphrase-multilingual-MiniLM-L12-v2`).

## Comandos Principales

En Linux / macOS / servidor usa `make <objetivo>`. En Windows PowerShell usa `.\make <objetivo>` (delega a `make.bat` con paridad exacta):

```powershell
# 1. Crear entorno virtual, instalar versiones fijas y descargar modelos locales (1 sola vez)
.\make install

# 2. Verificar calidad (ruff + black) y ejecutar tests en modo estricto OFFLINE
.\make test

# 3. Iniciar aplicación local (fases posteriores)
.\make run

# 4. Ejecutar evaluación completa (fases posteriores)
.\make eval
```
