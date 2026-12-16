# Evaluación reproducible del triaje

## Protocolo y conjunto de datos

- Casos sintéticos: 300.
- División congelada: {'desarrollo': 180, 'prueba': 120}. El archivo CSV versionado fija el split; las 21 frases del ejemplo se mantienen juntas en desarrollo.
- SHA-256 del CSV: `70ebcfa1d7b7a452288f754c3ff4079244d4d76bab469769bfad5265d62b24a8`.
- Semántica: desactivada explícitamente para reproducibilidad sin modelos opcionales.
- Ruido: funciones deterministas con semilla `20261215`.
- Los umbrales no se calibran con el conjunto de prueba. Las correcciones del ciclo actual se basaron únicamente en errores de desarrollo; el conjunto de prueba se evaluó después.

## Métricas (limpio frente a ruidoso)

| Split | Texto | Recall emergencia (IC Wilson 95 %) | Precisión emergencia (IC Wilson 95 %) | F1 macro (IC bootstrap 95 %) | F1 menciones | Exactitud aserción | p50 / p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| desarrollo | limpio | 100.0 % (86.2 %–100.0 %) | 100.0 % (86.2 %–100.0 %) | 99.1 % (96.7 %–100.0 %) | 88.9 % | 97.3 % | 193.88 / 324.62 |
| desarrollo | ruidoso | 100.0 % (86.2 %–100.0 %) | 100.0 % (86.2 %–100.0 %) | 98.0 % (94.3 %–100.0 %) | 89.1 % | 96.7 % | 195.13 / 303.51 |
| prueba | limpio | 97.5 % (87.1 %–99.6 %) | 100.0 % (91.0 %–100.0 %) | 95.9 % (84.9 %–100.0 %) | 97.1 % | 100.0 % | 194.14 / 411.88 |
| prueba | ruidoso | 97.5 % (87.1 %–99.6 %) | 100.0 % (91.0 %–100.0 %) | 92.5 % (73.4 %–100.0 %) | 90.2 % | 92.9 % | 250.09 / 345.13 |

Los intervalos de recall y precisión de emergencia son Wilson al 95 %; F1 macro, F1 de menciones y latencias usan bootstrap percentil al 95 %. Los intervalos reflejan incertidumbre muestral dentro de este corpus sintético; no son intervalos clínicos.

### Caída por ruido en recall de emergencia

- desarrollo: 100.0 % limpio a 100.0 % ruidoso (+0.00 puntos porcentuales).
- prueba: 97.5 % limpio a 97.5 % ruidoso (+0.00 puntos porcentuales).

## Matrices de confusión

### Desarrollo — limpio

| Esperado \ Predicho | EMERGENCIA | URGENTE | MODERADO | LEVE |
|---|---:|---:|---:|---:|
| EMERGENCIA | 24 | 0 | 0 | 0 |
| URGENTE | 0 | 16 | 0 | 1 |
| MODERADO | 0 | 0 | 13 | 0 |
| LEVE | 0 | 0 | 0 | 126 |

### Desarrollo — ruidoso

| Esperado \ Predicho | EMERGENCIA | URGENTE | MODERADO | LEVE |
|---|---:|---:|---:|---:|
| EMERGENCIA | 24 | 0 | 0 | 0 |
| URGENTE | 0 | 16 | 0 | 1 |
| MODERADO | 0 | 0 | 12 | 1 |
| LEVE | 0 | 0 | 0 | 126 |

### Prueba — limpio

| Esperado \ Predicho | EMERGENCIA | URGENTE | MODERADO | LEVE |
|---|---:|---:|---:|---:|
| EMERGENCIA | 39 | 0 | 0 | 1 |
| URGENTE | 0 | 5 | 1 | 0 |
| MODERADO | 0 | 0 | 9 | 0 |
| LEVE | 0 | 0 | 0 | 65 |

### Prueba — ruidoso

| Esperado \ Predicho | EMERGENCIA | URGENTE | MODERADO | LEVE |
|---|---:|---:|---:|---:|
| EMERGENCIA | 39 | 0 | 0 | 1 |
| URGENTE | 0 | 4 | 0 | 2 |
| MODERADO | 0 | 0 | 8 | 1 |
| LEVE | 0 | 0 | 0 | 65 |

## Resultados por categoría

Las categorías se calculan sobre cada split/modo para identificar concentraciones de error; los casos no se reponderan.

### Desarrollo — texto limpio

| Categoría | Casos | Niveles incorrectos | Falsos negativos de emergencia |
|---|---:|---:|---:|
| absurdo | 2 | 0 | 0 |
| ambiguo | 5 | 1 | 0 |
| correccion_sino | 6 | 0 | 0 |
| elipsis | 4 | 0 | 0 |
| errores_ortograficos | 12 | 0 | 0 |
| frase_ejemplo | 1 | 0 | 0 |
| fuera_de_dominio | 1 | 0 | 0 |
| hipotetico | 8 | 0 | 0 |
| incierto | 4 | 0 | 0 |
| jerga_peruana | 8 | 0 | 0 |
| mensaje_minimo | 5 | 0 | 0 |
| mensajes_largos_desordenados | 35 | 0 | 0 |
| negacion_con_contraste | 11 | 0 | 0 |
| negacion_simple | 34 | 0 | 0 |
| pasado | 12 | 0 | 0 |
| sin_puntuacion | 7 | 0 | 0 |
| sin_tildes | 6 | 0 | 0 |
| sintoma_afirmado | 16 | 0 | 0 |
| tercera_persona | 3 | 0 | 0 |

### Prueba — texto limpio

| Categoría | Casos | Niveles incorrectos | Falsos negativos de emergencia |
|---|---:|---:|---:|
| absurdo | 1 | 0 | 0 |
| ambiguo | 2 | 0 | 0 |
| bandera_roja_afirmada | 39 | 1 | 1 |
| errores_ortograficos | 5 | 0 | 0 |
| fuera_de_dominio | 1 | 0 | 0 |
| hipotetico | 5 | 0 | 0 |
| incierto | 1 | 0 | 0 |
| jerga_peruana | 4 | 0 | 0 |
| mensaje_minimo | 4 | 0 | 0 |
| mensajes_largos_desordenados | 17 | 1 | 0 |
| negacion_con_contraste | 4 | 0 | 0 |
| negacion_simple | 12 | 0 | 0 |
| pasado | 1 | 0 | 0 |
| sin_puntuacion | 4 | 0 | 0 |
| sin_tildes | 5 | 0 | 0 |
| sintoma_afirmado | 14 | 0 | 0 |
| tercera_persona | 1 | 0 | 0 |

## Todos los falsos negativos de emergencia

Total en las cuatro evaluaciones (desarrollo/prueba × limpio/ruidoso): **2**.
No se ocultaron ni se descartaron errores. La traza enumera menciones, capa de extracción, confianza, aserción, ambigüedades y reglas de riesgo.

### BR_BR_09_ABDOMEN_AGUDO_1 — prueba / limpio

- Categoría: bandera_roja_afirmada. Nivel esperado: EMERGENCIA; predicho: LEVE.
- Texto evaluado: `dolor abdominal intenso y súbito`
- Menciones esperadas: `[{"concepto": "BR_09_ABDOMEN_AGUDO", "asercion": "PRESENTE"}]`
- Menciones detectadas: `[]`
- Traza de extracción: `[{"capa": "exacta", "resultado": "0 menciones", "confianza": null, "umbral": null, "justificacion": "Léxico YAML comparado ignorando tildes y con correcciones previas."}, {"capa": "difusa", "resultado": "0 menciones", "confianza": null, "umbral": 0.84, "justificacion": "rapidfuzz solo se aplica sobre spans no cubiertos por coincidencias exactas."}, {"capa": "semantica", "resultado": "0 menciones; estado=desactivado", "confianza": null, "umbral": 0.82, "justificacion": "La capa semántica se desactivó explícitamente en esta evaluación reproducible; el umbral conservador no se ajustó con datos de prueba."}]`
- Ambigüedades: `[]`
- Traza de riesgo: `[{"regla": "R6_NIVEL_FINAL", "decision": "LEVE", "evidencia": "puntaje=0.000; confirmacion=False", "justificacion": "Se asignó nivel LEVE porque el puntaje acumulado de síntomas (0.00) se evaluó con el umbral moderado configurado (0.75)."}]`

### BR_BR_09_ABDOMEN_AGUDO_1 — prueba / ruidoso

- Categoría: bandera_roja_afirmada. Nivel esperado: EMERGENCIA; predicho: LEVE.
- Texto evaluado: `dolor abdominal intenso y súbitto`
- Menciones esperadas: `[{"concepto": "BR_09_ABDOMEN_AGUDO", "asercion": "PRESENTE"}]`
- Menciones detectadas: `[]`
- Traza de extracción: `[{"capa": "exacta", "resultado": "0 menciones", "confianza": null, "umbral": null, "justificacion": "Léxico YAML comparado ignorando tildes y con correcciones previas."}, {"capa": "difusa", "resultado": "0 menciones", "confianza": null, "umbral": 0.84, "justificacion": "rapidfuzz solo se aplica sobre spans no cubiertos por coincidencias exactas."}, {"capa": "semantica", "resultado": "0 menciones; estado=desactivado", "confianza": null, "umbral": 0.82, "justificacion": "La capa semántica se desactivó explícitamente en esta evaluación reproducible; el umbral conservador no se ajustó con datos de prueba."}]`
- Ambigüedades: `[]`
- Traza de riesgo: `[{"regla": "R6_NIVEL_FINAL", "decision": "LEVE", "evidencia": "puntaje=0.000; confirmacion=False", "justificacion": "Se asignó nivel LEVE porque el puntaje acumulado de síntomas (0.00) se evaluó con el umbral moderado configurado (0.75)."}]`

## Limitaciones y alcance

Este corpus es sintético, pequeño y anotado para verificar reglas de software; no representa prevalencia, diversidad dialectal, ruido real ni complejidad clínica. Los niveles y conceptos son etiquetas de aceptación, no diagnósticos ni decisiones médicas validadas. No se debe interpretar el resultado como evidencia de seguridad, eficacia clínica o generalización a pacientes reales. Antes de cualquier uso clínico se requieren datos representativos, anotación experta independiente, revisión ética, validación prospectiva y supervisión profesional.
