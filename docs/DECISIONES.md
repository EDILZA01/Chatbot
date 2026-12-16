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

---

## Fase 3 — Segmentación en Cláusulas y Estado de Aserción

### ADR-009: Cláusulas como unidad primaria de alcance
- **Contexto:** Una negación detectada a nivel de oración completa se propaga incorrectamente a síntomas afirmados después de un contraste (*"no me duele la cabeza, pero sí tengo fiebre"*).
- **Decisión:** Primero separar las cláusulas por puntuación y por *pero, sino, y, aunque, sin embargo, además, también* y *ni*. La puntuación y los conectores de contraste/corrección son límites duros; los conectores aditivos no lo son por sí solos. Se usa el tokenizador/parser spaCy local cuando carga y un tokenizador de reglas como respaldo.
- **Justificación:** Cada mención se clasifica dentro de su cláusula y no hereda polaridad a través de un contraste. Los offsets de cada cláusula y mención siguen apuntando al texto original.

### ADR-010: Reglas explícitas para alcance de negación
- **Contexto:** El español conversacional expresa negación antes o después del síntoma, y la conjunción *ni* puede coordinar varios síntomas negados.
- **Decisión y justificación de alcance:**
  1. **Ventana previa máxima de cinco tokens:** cubre patrones como *"no me duele la cabeza"*, *"ya no me falta el aire"*, *"sin fiebre"* y *"nunca tos"* sin convertir una negación remota en una negación global.
  2. **Negación posterior local:** *"fiebre no"*, *"tampoco"* y *"para nada"* niegan la mención anterior dentro de la misma cláusula.
  3. **Límite en puntuación:** coma, punto, punto y coma, dos puntos, interrogación y exclamación cierran el alcance; así no se filtra la polaridad entre enunciados unidos en un mismo mensaje.
  4. **Límite en contraste/corrección:** *pero, aunque, sin embargo* y *sino* cierran el alcance negativo. El énfasis afirmativo *"pero sí tengo"* establece PRESENTE y nunca queda bajo la negación de la cláusula izquierda.
  5. **Continuidad aditiva:** *ni ... ni* niega cada elemento; una negación se puede extender por *y/también* a la cláusula aditiva inmediata. El sujeto, la incertidumbre y el tiempo también continúan por coordinación aditiva (*"mi hijo tiene fiebre y tos"*, *"ayer tuve fiebre y tos"*). Esto permite interpretar elipsis sin hacer que *pero* o la puntuación reabran el alcance.
  6. **Doble negación gramatical:** patrones explícitos como *"no es que no..."* se tratan como afirmativos; dos palabras negativas aisladas no bastan para invertir la polaridad.
  7. **Separación entre polaridad y sujeto:** incertidumbre, condición hipotética y tiempo pasado se resuelven antes de la negación simple; la negación explícita de un tercero permanece NEGADO, mientras su identidad se conserva en `sujeto`. OTRA_PERSONA etiqueta una afirmación actual de un tercero. Así *"mi hijo no tiene fiebre"* no se convierte en una bandera activa.
  8. **Corrección con sino:** en *"no me duele el pecho sino adentro"*, se niega solo el lugar descartado; *adentro* queda PRESENTE como corrección de ubicación y se enlaza al sitio clínico previo afirmado (por ejemplo, corazón). No se invierte la polaridad del síntoma.
- **Trazabilidad:** Cada salida incluye concepto, texto original, offset inicial/final, estado, ID de cláusula, sujeto y confianza; intensidad y vínculos de elipsis/corrección se adjuntan cuando aplican. Las inferencias por elipsis se marcan como tales y llevan confianza menor que las coincidencias léxicas.

---

## Fase 4 — Extracción Multicapa y Ambigüedad

### ADR-011: Prioridad léxica, coincidencia aproximada y respaldo semántico local
- **Decisión:** El extractor prioriza menciones del léxico YAML normalizadas sin tildes/correcciones registradas y añade coincidencias por lema spaCy, luego usa RapidFuzz únicamente en spans no cubiertos. Sentence-Transformers es el último recurso para cláusulas sin síntoma identificado; está restringido al modelo local/offline, toma referencias del YAML y requiere coseno mínimo `max(0.82, umbrales.semantico_similitud_minima)`. La capa puede apagarse o queda inactiva si no carga el artefacto.
- **Calibración:** Al implementar esta fase, `data/` y `reports/` solo contenían `.gitkeep`; no había datos de desarrollo anotados. En la fase 9 se añadió un conjunto sintético de desarrollo, pero no se usa para calibrar la capa semántica: la evaluación reproducible la desactiva y los ejemplos sintéticos no son una base clínica válida para ajustar similitud. Se mantiene el piso conservador de 0.82; ningún dato del split de prueba se usa para ajustarlo.
- **Justificación:** Evita sobreajustar a ejemplos sintéticos y que una similitud semántica compita con una negación explícita. Aun si la capa semántica no está disponible, los resultados exactos, aproximados y las inferencias seguras siguen operativos.

### ADR-012: Entidades tipadas y umbrales transparentes
- **Decisión:** Duraciones, escalas numéricas, adjetivos de intensidad, temperaturas, descriptores de dolor/irradiación, comorbilidades, embarazo, edad y sujeto se devuelven con fragmento original, offsets y trazabilidad. Los valores adjetivales mapean a rangos orientativos `/10_estimado`, nunca a una puntuación literal. Las temperaturas se convierten en categorías febriles usando umbrales explícitos de 37.5, 38, 39 y 40 °C.
- **Justificación:** Permite al diálogo usar valores sin confundir inferencias lingüísticas con datos cuantitativos declarados; los umbrales son reglas transparentes y no diagnóstico.

### ADR-013: Ambigüedad clínica no equivale a descarte
- **Decisión:** Un dolor sin sitio genera una pregunta pendiente; corazón aislado permanece como bandera roja probable de baja confianza que requiere confirmación. Corazón más descriptor interno/dolor sin verbo produce síntoma inferido y posible bandera roja con traza y confianza. La corrección *sino adentro* conserva la negación del pecho exterior y representa por separado la molestia interna probable.
- **Justificación:** El diálogo debe confirmar señales potencialmente graves, no suprimirlas porque la expresión sea incompleta. Los estados NEGADO y PASADO nunca se convierten en síntomas actuales por fuzzy o semántica.

## Fase 5 — Priorización de Riesgo

### ADR-014: Cortocircuito de banderas rojas y aclaración única
- **Decisión:** Una bandera roja PRESENTE activa EMERGENCIA sin ponderar su peso ordinario. Una bandera INCIERTA con confianza `>= 0.85` también activa EMERGENCIA; una probable de menor confianza queda URGENTE y pide una sola confirmación prioritaria. Solo una negación inequívoca de esa misma bandera la descarta; una respuesta afirmativa, vacía o ambigua escala a EMERGENCIA.
- **Alcance de aserción:** NEGADO y HIPOTÉTICO no suman riesgo actual. PASADO aporta el 20 % del peso normal y nunca activa por sí solo el cortocircuito. OTRA_PERSONA se evalúa con el mismo peso que PRESENTE para su paciente, sin trasladar edad o comorbilidades entre sujetos.
- **Justificación:** Se conserva sensibilidad para señales graves sin tratar una mención negada o una hipótesis como emergencia. La confianza solo modula una mención INCIERTA; una afirmación actual no queda anulada por una confianza léxica baja.

### ADR-015: Puntaje acumulado y poblaciones especiales
- **Decisión:** El puntaje suma el peso YAML del síntoma por su factor de aserción y aporta la confianza de señales rojas ponderada por su estado; repeticiones del mismo concepto para la misma persona no se cuentan varias veces. El umbral `riesgo_acumulado_alerta_moderada` configura MODERADO y el doble de ese umbral configura URGENTE. Las reglas de cortocircuito y poblaciones especiales prevalecen; el puntaje agregado por sí solo no convierte síntomas comunes en EMERGENCIA.
- **Reglas especiales:** Fiebre en lactante de edad desconocida requiere URGENTE y menor de tres meses activa EMERGENCIA; embarazo con sangrado, adulto mayor con cardiopatía y síntoma actual, e inmunosupresión con síntoma actual requieren al menos URGENTE. Fiebre alta con señal torácica/cardíaca exige al menos URGENTE y una señal torácica afirmada escala a EMERGENCIA.
- **Justificación:** `config.yaml` define solo el umbral acumulado moderado; derivar el umbral urgente como su doble evita inventar otro ajuste no calibrado y mantiene todos los niveles acumulados trazables.

### ADR-016: Monotonicidad entre turnos
- **Decisión:** El gestor puede pasar el `ResultadoRiesgo` previo en `riesgo_previo`. Una EMERGENCIA previa se conserva hasta que el turno actual incluya una mención NEGADA de cada bandera que la activó; negar otra bandera o no mencionar la anterior no reduce el nivel.
- **Trazabilidad:** Cada decisión incluye regla, evidencia y explicación en español. La salida Pydantic se serializa a JSON y conserva los estados de banderas, incluida la negación explícita que permite salir de una emergencia previa. Los estados NEGADO y PASADO nunca se convierten en síntomas actuales por fuzzy o semántica.

## Fase 6 — Gestor Conversacional como Máquina de Estados

### ADR-017: Recolección priorizada, una pregunta y correcciones por concepto
- **Decisión:** El gestor implementa estados explícitos para inicio, identificación del paciente, recolección, confirmación de banderas, evaluación y cierre. Confirma primero las banderas probables; después solicita edad cuando el paciente es otra persona y los datos clínicos faltantes. Cada turno devuelve como máximo una pregunta y las respuestas cortas se interpretan únicamente en relación con el dato pendiente.
- **Correcciones:** El último estado de aserción para un concepto y paciente reemplaza al anterior. Una negación reciente puede cancelar preguntas opcionales que ya no aplican. Cambiar explícitamente el paciente reasigna las menciones y descarta la edad previa para no transferirla al nuevo paciente.
- **Cierre y límites:** Una emergencia finaliza la conversación y no admite más preguntas. Cada dato admite como máximo dos intentos y la conversación respeta el máximo de turnos definido en `config.yaml`; al agotarse, entrega orientación prudente con la información disponible.
- **Justificación:** Evita bucles, conserva correcciones, da prioridad a señales potencialmente graves y reduce la carga del usuario sin convertir respuestas ambiguas en negaciones.

### ADR-018: Sesiones volátiles con TTL y sin transcripción
- **Decisión:** Las sesiones se mantienen en memoria del proceso, con TTL predeterminado de 30 minutos. Se conservan solo menciones y entidades estructuradas; se vacían texto original, offsets y trazas con evidencia antes de guardarlos en el estado acumulado. El texto entrante no se añade a logs ni a una transcripción persistente.
- **Limitación de despliegue:** En varias instancias o workers, una sesión puede desaparecer o no estar disponible en el proceso que recibe el siguiente turno. El despliegue debe habilitar afinidad de sesión o un almacén compartido con TTL, protegiendo los datos clínicos estructurados; nunca debe persistir la transcripción del usuario.
- **Justificación:** Cumple la retención limitada y minimiza datos mientras hace explícito que la memoria local por sí sola no ofrece continuidad entre procesos.

## Fase 7 — Generación de Mensajes Finales

### ADR-019: Plantillas locales con contenido clínico validado
- **Decisión:** `nlg.py` selecciona plantillas y aperturas de `mensajes.yaml` según el nivel que devolvió el motor. El resumen solo usa IDs de síntomas presentes en la traza de puntuación y conceptos de banderas con estado ACTIVA o PENDIENTE_CONFIRMACION; la pendiente y las menciones de baja confianza se formulan como posibilidades. NEGADO, PASADO e HIPOTETICO no se presentan como síntomas actuales. Las especialidades salen de la configuración del síntoma reconocido. Las recomendaciones y señales de alarma se expresan de forma general para no agregar síntomas que no estén en el estado.
- **Variación:** Cada nivel rota aperturas definidas en YAML con un contador local protegido por bloqueo. La rotación cambia el tono, no el nivel, el resumen, la especialidad, los teléfonos ni el aviso legal.

## Fase 8 — API y Aplicación Web

### ADR-020: API de mínimo conocimiento y validación de frontera
- **Decisión:** FastAPI valida el mensaje antes de procesarlo y limita su tamaño a 1000 caracteres. Los errores de validación devuelven mensajes genéricos sin eco del contenido enviado; las excepciones internas devuelven un identificador de solicitud, nunca detalles ni trazas de excepción al cliente. El registro estructurado incluye nivel, turnos y estado/concepto de banderas, pero no el texto clínico ni el identificador de sesión.
- **Seguridad de transporte:** El límite de solicitudes usa una ventana deslizante por `request.client.host`; no se confía en `X-Forwarded-For`. CORS deniega orígenes cruzados salvo los orígenes HTTP(S) explícitos configurados. CSP, `nosniff`, protección de frames, política de referer, política de permisos y `no-store` se aplican a las respuestas. El frontend construye nodos DOM y asigna todo texto externo mediante `textContent`; los números de llamada se validan tanto en el modelo de salida como antes de formar enlaces `tel:`.
- **Depuración:** `/debug` se registra únicamente cuando `debug: true`. La respuesta contiene menciones y trazas saneadas en memoria, no texto original ni offsets que revelen fragmentos del mensaje. La interfaz mantiene oculto el control explicativo si la API indica que debug está desactivado.

### ADR-021: Estado web volátil y despliegue multiproceso
- **Decisión:** No se guarda una transcripción. El gestor conserva estado clínico estructurado en memoria con TTL; el limitador y la caché temporal de depuración también son locales al proceso y tienen capacidad acotada.
- **Limitación operativa:** Con varios workers o réplicas, una petición posterior puede llegar a otro proceso y no encontrar la sesión; asimismo, el límite por IP se aplica por proceso, no globalmente. Para desplegar varias instancias se requiere afinidad de sesión o un almacén compartido con TTL para estado estructurado y rate limiting. No se debe persistir texto original del usuario. Si se termina TLS en un proxy, configúrese de forma que la dirección de cliente confiable llegue por el canal de red del servidor; la aplicación deliberadamente no acepta cabeceras de IP reenviada.
- **Reescritura opcional:** Está desactivada por defecto. El consumidor puede inyectar un callback de modelo local; el resultado solo se usa si conserva nivel, resumen, especialidad cuando aplica, teléfonos y el texto legal exacto, no introduce signos de pregunta en EMERGENCIA y no añade vocabulario ajeno a la plantilla salvo conectores y expresiones empáticas permitidas. Si falla una validación, se entrega la plantilla original; las excepciones del callback se propagan para no ocultar fallos de ejecución.
- **Justificación:** Mantiene el texto auditable y evita que una reescritura invente síntomas, causas, teléfonos o una prioridad clínica distinta.

## Fase 9 — Evaluación Reproducible

### ADR-022: Separación por familias y congelamiento de prueba
- **Decisión:** El corpus sintético contiene 300 casos: 180 de desarrollo y 120 de prueba. Las 21 formulaciones de la frase de aceptación permanecen juntas en desarrollo. Las 13 banderas rojas tienen tres expresiones afirmadas distintas cada una en prueba; las familias completas se asignan a un único split. El evaluador valida el SHA-256 canónico del split de prueba (`021576bbb583228f4be86ae12a7f25d3cf78012e39a22491587a4b2de3d8d73a`) y se detiene si cambia.
- **Protocolo:** Cualquier ajuste de reglas o umbrales se hace solo con desarrollo. La prueba se ejecuta después de congelar el corpus; sus resultados se informan, pero no se usan para iterar. La capa opcional de sentence-transformers se desactiva para que las métricas sean reproducibles sin descargar modelos. El generador de ruido usa una semilla y transformaciones estables por ID de caso.
- **Métricas y auditoría:** `make eval` genera precisión/recall de emergencia con intervalos Wilson, F1 macro, matriz de confusión, F1 de menciones, exactitud de aserción, latencia p50/p95 y bootstrap determinista. Cada falso negativo en texto limpio o ruidoso se lista con la traza de extracción, aserción, ambigüedad y decisión de riesgo.
- **Limitación:** Los ejemplos son sintéticos y expresan expectativas de reglas, no prevalencia ni lenguaje clínico real muestreado. El ruido artificial no representa toda la variabilidad de dictado, dialecto, alfabetización, comorbilidad o contexto. Incluso resultados perfectos en este conjunto no estiman seguridad clínica ni generalizan a pacientes; se requerirían datos representativos, anotación experta independiente, validación prospectiva y supervisión clínica antes de cualquier uso sanitario.

### ADR-023: Desempeño de prueba y fallos no corregidos con prueba
- **Resultado:** La evaluación congelada obtuvo recall de emergencia de 97.5 % tanto limpia como ruidosa (39/40); precisión de emergencia de 100 %. Se conserva y documenta el único falso negativo: `BR_BR_09_ABDOMEN_AGUDO_1`, “dolor abdominal intenso y súbito”, no produjo ninguna mención en las capas exacta ni difusa. La traza completa, incluida la versión ruidosa “dolor abdominal intenso y súbitto”, aparece en `reports/evaluacion.md`.
- **Decisión:** No se ajustó el léxico, el fuzzy ni el umbral tras observar este fallo, porque pertenece al split de prueba congelado. Cualquier futura corrección debe proponerse y validarse primero con desarrollo; después requeriría una nueva prueba independiente, sin sustituir ni reetiquetar retrospectivamente este resultado.
- **Justificación:** El falso negativo evidencia una limitación real del reconocimiento de expresiones de abdomen agudo. Informarlo preserva la separación de datos y evita presentar el recall perfecto de desarrollo como evidencia de seguridad clínica.

## Continuar después de una orientación

### ADR-024: La orientación normal admite información adicional
- **Contexto:** Una respuesta de orientación no debe impedir que la persona añada síntomas o corrija información que recordó después.
- **Decisión:** Después de entregar una orientación no emergente, la sesión conserva el contexto y acepta nuevos mensajes. Cada aporte vuelve a pasar por extracción, actualización de aserciones y evaluación de riesgo; la orientación se actualiza y puede escalar inmediatamente a emergencia. No se repite el cuestionario solo por añadir un dato. La interfaz mantiene disponible el campo de texto y comunica que se puede seguir añadiendo información.
- **Límite de seguridad:** Una emergencia sigue siendo terminal: se bloquea el envío para no prolongar el diálogo ni retrasar la búsqueda de atención inmediata. “Nueva consulta” sigue disponible para empezar un caso separado. El máximo de turnos limita el cuestionario; los aportes voluntarios posteriores a la orientación no generan preguntas ni bucles y siguen sujetos al TTL y al límite de solicitudes.
- **Justificación:** La orientación es un resultado provisional, no una barrera para corregir o completar el relato; mantener el bloqueo de emergencia preserva el flujo seguro solicitado.
