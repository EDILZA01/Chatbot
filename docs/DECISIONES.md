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

---

## Fase 2 — Preprocesamiento Robusto con Trazabilidad de Offsets y Protección Léxica

### ADR-005: Alineación Carácter-a-Carácter tras Normalización Unicode NFC
- **Contexto:** Si un texto de entrada llega en Unicode descompuesto (`NFD`, común en macOS/iOS o copiado de mensajería, donde `á` ocupa 2 codepoints `a + U+0301`) o incluye emojis multipunto ZWJ (`😵‍💫`, `❤️‍🔥`), aplicar `.replace()` global antes de tokenizar desplaza todos los índices y corrompe los offsets respecto al texto original.
- **Decisión:** Construir primero un mapa de alineación `NFC -> offsets_originales` codepoint por codepoint, escanear tokens sobre la secuencia NFC recuperando `(orig_start, orig_end)` exactos y aplicar todas las transformaciones (traducción/descarte de emojis, reducción de repeticiones, abreviaturas, restauración de tildes y corrección ortográfica) a nivel de token individual.
- **Justificación:** Garantiza el invariante matemático `texto_original[token.start_char:token.end_char] == token.texto_original` para cualquier entrada Unicode arbitraria (verificado con `hypothesis`).

### ADR-006: Comparación sin Tildes Preservando la `ñ` del Español
- **Contexto:** Una eliminación ingenua de marcas diacríticas Unicode (`Mn` sobre `NFD`) convierte `ñ` en `n`, provocando colisiones semánticas graves en español (*daño* -> *dano*, *año* -> *ano*, *pequeño* -> *pequeno*). Asimismo, tildes diacríticas gramaticales (`si`/`sí`, `el`/`él`, `mi`/`mí`, `mas`/`más`) son ambiguas sin análisis sintáctico.
- **Decisión:**
  1. `quitar_tildes()` protege explícitamente `ñ/Ñ` antes de eliminar marcas agudas y diéresis (`áéíóúü -> aeiouu`).
  2. La restauración automática de tildes en `texto_normalizado` solo se aplica sobre términos clínicos inequívocos (`corazon -> corazón`, `vomito -> vómito`, `torax -> tórax`) y corrige tildes hipercorrectas erróneas (`maréo -> mareo`), exponiendo además `texto_sin_tildes` y `forma_sin_tildes` por token.
- **Justificación:** Permite equivalencia total entre `"corazon"` y `"corazón"` sin introducir falsas tildes diacríticas ni destruir la `ñ`.

### ADR-007: Defensa en Capas contra Sobrecorrección en `rapidfuzz`
- **Contexto:** En español existen decenas de pares mínimos entre palabras cotidianas y síntomas críticos (*pecas/pecho*, *liebre/fiebre*, *fibra/fiebre*, *bonito/vómito*, *calor-color/dolor*, *hago-lago/ahogo*, *marea/mareo*, *techo/pecho*). Un corrector difuso sin restricciones convertiría conversación inocua en falsas alarmas clínicas.
- **Decisión:** Arquitectura secuencial de 4 barreras configuradas en `config/preprocesamiento.yaml`:
  1. **Lista protegida prioritaria (`palabras_protegidas` + conectores de `modificadores.yaml`):** si el token está protegido (ej. `"pecas"`, `"bonito"`, `"liebre"`, `"adentro"`, `"sino"`), es intocable.
  2. **Abreviaturas y errores clínicos frecuentes auditados:** resolución determinista de chat (`q`, `xq`, `pq`, `tb`, `tmb`, `dl`, `kbza`) y variantes conocidas.
  3. **Filtro de vocabulario general español (`es_core_news_md`):** palabras válidas del español general con vector léxico conocido (excluyendo typos documentados en `/config`) no se envían al corrector difuso.
  4. **`rapidfuzz` (`DamerauLevenshtein.normalized_similarity`) dirigido exclusivamente al vocabulario clínico:** solo para tokens desconocidos con longitud `>= 4`, umbral adaptativo por longitud y exigencia obligatoria de **coincidencia de grupo ortográfico inicial hispano (`b/v`, `c/k/q`, `c/s/z`, `g/j`, `h` muda + vocal) o similitud fonética hispana alta (`clave_fonetica_es >= 0.84`)**.
- **Justificación:** Logra alta recuperación en errores reales de teclado y fonética peruana/andina (*pechi->pecho*, *fibre->fiebre*, *ajogo->ahogo*, *dolol->dolor*, *kabeza->cabeza*, *bomito->vómito*, *rrespirar/respiar->respirar*) con tasa 0 % de sobrecorrección sobre léxico protegido.

### ADR-008: Trazabilidad de Correcciones en Memoria sin PII en Logs de Sistema
- **Contexto:** El requisito 7 exige registrar `(original, corrección, motivo, confianza)` en el resultado de `preprocesar(texto)`, mientras que la Regla Permanente 7 prohíbe guardar datos personales o texto del usuario en logs.
- **Decisión:** El detalle de correcciones se devuelve únicamente en la estructura en memoria `ResultadoPreprocesamiento.correcciones`; el `logger` de Python nunca vuelca tokens crudos ni el texto del usuario a archivos ni salida estándar.
- **Justificación:** Satisface simultáneamente la auditabilidad del pipeline NLU y la privacidad clínica estricta.
