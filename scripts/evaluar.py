"""Evaluación reproducible del triaje sobre el corpus sintético congelado."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from triaje.config_loader import cargar_base_conocimiento
from triaje.extraccion import ResultadoExtraccion, extraer_menciones
from triaje.motor_riesgo import NivelRiesgo, ResultadoRiesgo, evaluar_riesgo

if __package__:
    from scripts.ruido import aplicar_ruido
else:
    from ruido import aplicar_ruido

ROOT = Path(__file__).resolve().parent.parent
CASOS_PATH = ROOT / "data" / "casos.csv"
REPORT_PATH = ROOT / "reports" / "evaluacion.md"
RESULTS_PATH = ROOT / "reports" / "evaluacion_resultados.json"
NOTEBOOK_PATH = ROOT / "notebooks" / "evaluacion.ipynb"
TEST_SPLIT_SHA256 = "021576bbb583228f4be86ae12a7f25d3cf78012e39a22491587a4b2de3d8d73a"
NIVELES = tuple(nivel.value for nivel in NivelRiesgo)
COLUMNAS = {
    "id",
    "texto",
    "categoria",
    "nivel_esperado",
    "es_emergencia",
    "menciones_esperadas",
    "split",
}
LIMITACIONES = (
    "Este corpus es sintético, pequeño y anotado para verificar reglas de software; "
    "no representa prevalencia, diversidad dialectal, ruido real ni complejidad clínica. "
    "Los niveles y conceptos son etiquetas de aceptación, no diagnósticos ni decisiones "
    "médicas validadas. No se debe interpretar el resultado como evidencia de seguridad, "
    "eficacia clínica o generalización a pacientes reales. Antes de cualquier uso clínico "
    "se requieren datos representativos, anotación experta independiente, revisión ética, "
    "validación prospectiva y supervisión profesional."
)


@dataclass(frozen=True)
class CasoEvaluado:
    fila: dict[str, str]
    texto_evaluado: str
    ruido_aplicado: tuple[str, ...]
    nivel_predicho: str
    emergencia_predicha: bool
    menciones_predichas: tuple[tuple[str, str], ...]
    extraccion: ResultadoExtraccion
    riesgo: ResultadoRiesgo
    latencia_ms: float


def _leer_casos(path: Path = CASOS_PATH) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as archivo:
        reader = csv.DictReader(archivo)
        if set(reader.fieldnames or ()) != COLUMNAS:
            raise ValueError(f"El CSV debe tener exactamente estas columnas: {sorted(COLUMNAS)}")
        filas = list(reader)
    if len(filas) < 250:
        raise ValueError(f"Se requieren al menos 250 casos; se encontraron {len(filas)}.")
    if len({fila["id"] for fila in filas}) != len(filas):
        raise ValueError("El corpus contiene IDs duplicados.")
    for fila in filas:
        if fila["split"] not in {"desarrollo", "prueba"}:
            raise ValueError(f"Split no reconocido en {fila['id']}: {fila['split']}")
        if fila["nivel_esperado"] not in NIVELES:
            raise ValueError(f"Nivel esperado inválido en {fila['id']}.")
        esperado_emergencia = fila["nivel_esperado"] == "EMERGENCIA"
        if fila["es_emergencia"].casefold() != str(esperado_emergencia).lower():
            raise ValueError(f"Nivel y es_emergencia no concuerdan en {fila['id']}.")
        menciones = json.loads(fila["menciones_esperadas"])
        if not isinstance(menciones, list) or any(
            not isinstance(mencion, dict)
            or set(mencion) != {"concepto", "asercion"}
            or not isinstance(mencion["concepto"], str)
            or not isinstance(mencion["asercion"], str)
            for mencion in menciones
        ):
            raise ValueError(f"JSON de menciones inválido en {fila['id']}.")
    conteo_split = Counter(fila["split"] for fila in filas)
    if conteo_split["desarrollo"] / len(filas) != 0.6:
        raise ValueError(f"El split de desarrollo no es 60 %: {dict(conteo_split)}")
    if conteo_split["prueba"] / len(filas) != 0.4:
        raise ValueError(f"El split de prueba no es 40 %: {dict(conteo_split)}")
    ejemplos = [fila for fila in filas if fila["id"].startswith("EX_")]
    if len(ejemplos) < 21 or {fila["split"] for fila in ejemplos} != {"desarrollo"}:
        raise ValueError("La frase ejemplo y sus variantes deben permanecer juntas en desarrollo.")
    prueba_canonica = sorted(
        (fila for fila in filas if fila["split"] == "prueba"),
        key=lambda fila: fila["id"],
    )
    checksum_prueba = hashlib.sha256(
        json.dumps(
            prueba_canonica,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    if checksum_prueba != TEST_SPLIT_SHA256:
        raise ValueError(
            "El split de prueba cambió respecto de su versión congelada; "
            "no se permite evaluarlo como si fuera el mismo conjunto."
        )
    return filas


def _validar_cobertura_banderas(
    filas: list[dict[str, str]],
    base: Any,
) -> None:
    prueba = [fila for fila in filas if fila["split"] == "prueba"]
    positivas = [fila for fila in prueba if fila["categoria"] == "bandera_roja_afirmada"]
    expresiones_por_bandera: defaultdict[str, set[str]] = defaultdict(set)
    for fila in positivas:
        for mencion in json.loads(fila["menciones_esperadas"]):
            if mencion["asercion"] == "PRESENTE":
                expresiones_por_bandera[mencion["concepto"]].add(fila["texto"])
    faltantes = {
        bandera.id
        for bandera in base.banderas_rojas
        if len(expresiones_por_bandera[bandera.id]) != 3
    }
    if faltantes:
        raise ValueError(
            "El conjunto de prueba debe contener tres expresiones distintas y afirmadas "
            "por bandera roja; "
            f"faltan o tienen conteo incorrecto: {sorted(faltantes)}."
        )


def _evaluar_fila(
    fila: dict[str, str],
    *,
    base: Any,
    con_ruido: bool,
    semilla: int,
) -> CasoEvaluado:
    alteracion = (
        aplicar_ruido(fila["texto"], caso_id=fila["id"], semilla=semilla) if con_ruido else None
    )
    texto = alteracion.texto if alteracion else fila["texto"]
    inicio = time.perf_counter_ns()
    extraccion = extraer_menciones(texto, base=base, usar_semantica=False)
    riesgo = evaluar_riesgo(
        extraccion.menciones,
        extraccion.entidades,
        extraccion.ambiguedades,
        base=base,
    )
    latencia_ms = (time.perf_counter_ns() - inicio) / 1_000_000
    menciones = tuple(
        (mencion.concepto, mencion.asercion.value)
        for mencion in extraccion.menciones
        if mencion.tipo != "parte_cuerpo"
    )
    return CasoEvaluado(
        fila=fila,
        texto_evaluado=texto,
        ruido_aplicado=alteracion.operaciones if alteracion else (),
        nivel_predicho=riesgo.nivel.value,
        emergencia_predicha=riesgo.nivel == NivelRiesgo.EMERGENCIA,
        menciones_predichas=menciones,
        extraccion=extraccion,
        riesgo=riesgo,
        latencia_ms=latencia_ms,
    )


def _f1(verdaderos: int, falsos_positivos: int, falsos_negativos: int) -> float:
    denominador = 2 * verdaderos + falsos_positivos + falsos_negativos
    return 2 * verdaderos / denominador if denominador else 0.0


def _wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float] | None:
    if total == 0:
        return None
    proporción = successes / total
    divisor = 1 + z * z / total
    centro = (proporción + z * z / (2 * total)) / divisor
    radio = (
        z * math.sqrt(proporción * (1 - proporción) / total + z * z / (4 * total * total)) / divisor
    )
    return [max(0.0, centro - radio), min(1.0, centro + radio)]


def _percentil(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[index]


def _contadores_menciones(
    resultados: list[CasoEvaluado],
) -> tuple[int, int, int, int, int]:
    tp = fp = fn = concept_matches = 0
    for result in resultados:
        esperadas = Counter(
            (item["concepto"], item["asercion"])
            for item in json.loads(result.fila["menciones_esperadas"])
        )
        predichas = Counter(result.menciones_predichas)
        tp += sum((esperadas & predichas).values())
        fp += sum((predichas - esperadas).values())
        fn += sum((esperadas - predichas).values())
        por_concepto_esperado: Counter[str] = Counter()
        por_concepto_predicho: Counter[str] = Counter()
        for (concepto, _estado), cantidad in esperadas.items():
            por_concepto_esperado[concepto] += cantidad
        for (concepto, _estado), cantidad in predichas.items():
            por_concepto_predicho[concepto] += cantidad
        concept_matches += sum(
            min(cantidad, por_concepto_predicho[concepto])
            for concepto, cantidad in por_concepto_esperado.items()
        )
    # La exactitud de aserción usa menciones emparejadas por concepto, no por polaridad.
    assertion_correct = 0
    for result in resultados:
        esperadas = Counter(
            (item["concepto"], item["asercion"])
            for item in json.loads(result.fila["menciones_esperadas"])
        )
        predichas = Counter(result.menciones_predichas)
        assertion_correct += sum((esperadas & predichas).values())
    return tp, fp, fn, concept_matches, assertion_correct


def _metricas(resultados: list[CasoEvaluado], *, bootstrap_rounds: int = 300) -> dict[str, Any]:
    matrix = {expected: Counter() for expected in NIVELES}
    tp = fp = fn = 0
    for result in resultados:
        esperado = result.fila["nivel_esperado"]
        predicho = result.nivel_predicho
        matrix[esperado][predicho] += 1
        verdad_emergencia = result.fila["es_emergencia"] == "true"
        if verdad_emergencia and result.emergencia_predicha:
            tp += 1
        elif not verdad_emergencia and result.emergencia_predicha:
            fp += 1
        elif verdad_emergencia and not result.emergencia_predicha:
            fn += 1

    f1_por_nivel: dict[str, float] = {}
    for nivel in NIVELES:
        verdadero = matrix[nivel][nivel]
        falsos_positivos = sum(matrix[esperado][nivel] for esperado in NIVELES if esperado != nivel)
        falsos_negativos = sum(matrix[nivel][predicho] for predicho in NIVELES if predicho != nivel)
        f1_por_nivel[nivel] = _f1(verdadero, falsos_positivos, falsos_negativos)
    macro_f1 = statistics.mean(f1_por_nivel.values())

    menciones_tp, menciones_fp, menciones_fn, conceptos_matched, aserciones_correctas = (
        _contadores_menciones(resultados)
    )
    total_esperadas = menciones_tp + menciones_fn
    total_predichas = menciones_tp + menciones_fp
    matched_total = 0
    for result in resultados:
        esperadas = Counter(
            item["concepto"] for item in json.loads(result.fila["menciones_esperadas"])
        )
        predichas = Counter(concepto for concepto, _estado in result.menciones_predichas)
        matched_total += sum(
            min(cantidad, predichas[concepto]) for concepto, cantidad in esperadas.items()
        )
    assertion_accuracy = aserciones_correctas / matched_total if matched_total else 0.0

    confusion = [[matrix[expected][predicted] for predicted in NIVELES] for expected in NIVELES]
    latencies = [result.latencia_ms for result in resultados]
    noise_operations = Counter(
        operation for result in resultados for operation in result.ruido_aplicado
    )
    return {
        "n": len(resultados),
        "emergency": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "recall_ci95_wilson": _wilson(tp, tp + fn),
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "precision_ci95_wilson": _wilson(tp, tp + fp),
        },
        "macro_f1": macro_f1,
        "f1_by_level": f1_por_nivel,
        "confusion_labels": list(NIVELES),
        "confusion_matrix": confusion,
        "mentions": {
            "tp": menciones_tp,
            "fp": menciones_fp,
            "fn": menciones_fn,
            "precision": menciones_tp / total_predichas if total_predichas else 0.0,
            "recall": menciones_tp / total_esperadas if total_esperadas else 0.0,
            "f1": _f1(menciones_tp, menciones_fp, menciones_fn),
            "assertion_accuracy": assertion_accuracy,
            "concept_matches": conceptos_matched,
            "matched_total": matched_total,
        },
        "latency_ms": {
            "p50": _percentil(latencies, 0.50),
            "p95": _percentil(latencies, 0.95),
        },
        "noise_operations": dict(noise_operations),
        "errors_by_category": _errores_por_categoria(resultados),
        "_bootstrap_input": resultados,
    }


def _errores_por_categoria(resultados: list[CasoEvaluado]) -> dict[str, dict[str, int]]:
    resumen: dict[str, dict[str, int]] = {}
    for result in resultados:
        categoria = result.fila["categoria"]
        valores = resumen.setdefault(
            categoria, {"casos": 0, "niveles_incorrectos": 0, "falsos_negativos": 0}
        )
        valores["casos"] += 1
        incorrecto = result.nivel_predicho != result.fila["nivel_esperado"]
        valores["niveles_incorrectos"] += int(incorrecto)
        valores["falsos_negativos"] += int(
            result.fila["es_emergencia"] == "true" and not result.emergencia_predicha
        )
    return resumen


def _bootstrap(
    resultados: list[CasoEvaluado],
    métrica: str,
    *,
    semilla: int,
    repeticiones: int,
) -> list[float] | None:
    if not resultados:
        return None
    rng = random.Random(semilla)
    muestras: list[float] = []
    for _ in range(repeticiones):
        sample = [resultados[rng.randrange(len(resultados))] for _ in resultados]
        if métrica == "macro_f1":
            matriz = {nivel: Counter() for nivel in NIVELES}
            for item in sample:
                matriz[item.fila["nivel_esperado"]][item.nivel_predicho] += 1
            scores = []
            for nivel in NIVELES:
                tp = matriz[nivel][nivel]
                fp = sum(matriz[actual][nivel] for actual in NIVELES if actual != nivel)
                fn = sum(matriz[nivel][otro] for otro in NIVELES if otro != nivel)
                scores.append(_f1(tp, fp, fn))
            muestras.append(statistics.mean(scores))
        elif métrica == "mention_f1":
            true_positive = false_positive = false_negative = 0
            for item in sample:
                expected = Counter(
                    (entry["concepto"], entry["asercion"])
                    for entry in json.loads(item.fila["menciones_esperadas"])
                )
                predicted = Counter(item.menciones_predichas)
                true_positive += sum((expected & predicted).values())
                false_positive += sum((predicted - expected).values())
                false_negative += sum((expected - predicted).values())
            muestras.append(_f1(true_positive, false_positive, false_negative))
        elif métrica in {"p50", "p95"}:
            q = 0.50 if métrica == "p50" else 0.95
            muestras.append(_percentil([item.latencia_ms for item in sample], q))
    return [_percentil(muestras, 0.025), _percentil(muestras, 0.975)] if muestras else None


def _false_negatives(resultados: list[CasoEvaluado], modo: str) -> list[dict[str, Any]]:
    errores = []
    for result in resultados:
        if result.fila["es_emergencia"] != "true" or result.emergencia_predicha:
            continue
        errores.append(
            {
                "id": result.fila["id"],
                "categoria": result.fila["categoria"],
                "split": result.fila["split"],
                "modo": modo,
                "texto_original": result.fila["texto"],
                "texto_evaluado": result.texto_evaluado,
                "nivel_esperado": result.fila["nivel_esperado"],
                "nivel_predicho": result.nivel_predicho,
                "menciones_esperadas": json.loads(result.fila["menciones_esperadas"]),
                "menciones_detectadas": [
                    {
                        "concepto": mencion.concepto,
                        "asercion": mencion.asercion.value,
                        "confianza": mencion.confianza,
                        "capa": mencion.capa,
                        "traza": [item.model_dump(mode="json") for item in mencion.traza],
                    }
                    for mencion in result.extraccion.menciones
                ],
                "traza_extraccion": [
                    item.model_dump(mode="json") for item in result.extraccion.traza
                ],
                "ambiguedades": [
                    item.model_dump(mode="json") for item in result.extraccion.ambiguedades
                ],
                "traza_riesgo": [item.model_dump(mode="json") for item in result.riesgo.traza],
            }
        )
    return errores


def _publicar_intervalos(
    metricas: dict[str, Any],
    resultados: list[CasoEvaluado],
    *,
    seed: int,
    repeticiones: int,
) -> None:
    metricas["macro_f1_ci95_bootstrap"] = _bootstrap(
        resultados, "macro_f1", semilla=seed, repeticiones=repeticiones
    )
    metricas["mentions"]["f1_ci95_bootstrap"] = _bootstrap(
        resultados, "mention_f1", semilla=seed + 1, repeticiones=repeticiones
    )
    metricas["latency_ms"]["p50_ci95_bootstrap"] = _bootstrap(
        resultados, "p50", semilla=seed + 2, repeticiones=repeticiones
    )
    metricas["latency_ms"]["p95_ci95_bootstrap"] = _bootstrap(
        resultados, "p95", semilla=seed + 3, repeticiones=repeticiones
    )
    metricas.pop("_bootstrap_input", None)


def _porcentaje(valor: float) -> str:
    return f"{100 * valor:.1f} %"


def _tabla_metricas(informe: dict[str, Any]) -> str:
    filas = [
        "| Split | Texto | Recall emergencia (IC Wilson 95 %) | "
        "Precisión emergencia (IC Wilson 95 %) | F1 macro (IC bootstrap 95 %) | "
        "F1 menciones | Exactitud aserción | p50 / p95 ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _clave, resultado in informe["runs"].items():
        m = resultado["metricas"]
        recall_ci = m["emergency"]["recall_ci95_wilson"]
        precision_ci = m["emergency"]["precision_ci95_wilson"]
        macro_ci = m["macro_f1_ci95_bootstrap"]
        filas.append(
            "| {split} | {modo} | {recall} ({rlo}–{rhi}) | {precision} ({plo}–{phi}) | "
            "{macro} ({flo}–{fhi}) | {mention} | {assertion} | {p50:.2f} / {p95:.2f} |".format(
                split=resultado["split"],
                modo=resultado["modo"],
                recall=_porcentaje(m["emergency"]["recall"]),
                rlo=_porcentaje(recall_ci[0]) if recall_ci else "n/d",
                rhi=_porcentaje(recall_ci[1]) if recall_ci else "n/d",
                precision=_porcentaje(m["emergency"]["precision"]),
                plo=_porcentaje(precision_ci[0]) if precision_ci else "n/d",
                phi=_porcentaje(precision_ci[1]) if precision_ci else "n/d",
                macro=_porcentaje(m["macro_f1"]),
                flo=_porcentaje(macro_ci[0]) if macro_ci else "n/d",
                fhi=_porcentaje(macro_ci[1]) if macro_ci else "n/d",
                mention=_porcentaje(m["mentions"]["f1"]),
                assertion=_porcentaje(m["mentions"]["assertion_accuracy"]),
                p50=m["latency_ms"]["p50"],
                p95=m["latency_ms"]["p95"],
            )
        )
    return "\n".join(filas)


def _tabla_confusion(metricas: dict[str, Any]) -> str:
    niveles = metricas["confusion_labels"]
    filas = [
        "| Esperado \\ Predicho | " + " | ".join(niveles) + " |",
        "|---|" + "---:|" * len(niveles),
    ]
    for esperado, conteos in zip(niveles, metricas["confusion_matrix"], strict=True):
        filas.append("| " + esperado + " | " + " | ".join(map(str, conteos)) + " |")
    return "\n".join(filas)


def _crear_informe(
    filas: list[dict[str, str]],
    evaluados: dict[str, list[CasoEvaluado]],
    repeticiones: int,
) -> dict[str, Any]:
    informe: dict[str, Any] = {
        "schema_version": 1,
        "dataset": {
            "casos": len(filas),
            "sha256_csv": __import__("hashlib").sha256(CASOS_PATH.read_bytes()).hexdigest(),
            "splits": dict(Counter(fila["split"] for fila in filas)),
            "semantica": "desactivada explícitamente para reproducibilidad sin modelos opcionales",
            "semilla_ruido": 20261215,
            "bootstrap_repeticiones": repeticiones,
        },
        "runs": {},
        "falsos_negativos_emergencia": [],
    }
    for clave, resultados in evaluados.items():
        split, modo = clave.split(":")
        metricas = _metricas(resultados)
        seed = 20261215 + sum(ord(char) for char in clave)
        _publicar_intervalos(metricas, resultados, seed=seed, repeticiones=repeticiones)
        informe["runs"][clave] = {
            "split": split,
            "modo": modo,
            "metricas": metricas,
        }
        informe["falsos_negativos_emergencia"].extend(_false_negatives(resultados, modo))
    for split in ("desarrollo", "prueba"):
        limpio = informe["runs"][f"{split}:limpio"]["metricas"]["emergency"]["recall"]
        ruidoso = informe["runs"][f"{split}:ruidoso"]["metricas"]["emergency"]["recall"]
        informe["runs"][f"{split}:ruidoso"]["caida_recall_pp"] = round((ruidoso - limpio) * 100, 2)
    return informe


def _markdown(informe: dict[str, Any]) -> str:
    secciones = [
        "# Evaluación reproducible del triaje",
        "",
        "## Protocolo y conjunto de datos",
        "",
        f"- Casos sintéticos: {informe['dataset']['casos']}.",
        f"- División congelada: {informe['dataset']['splits']}. "
        "El archivo CSV versionado fija el split; "
        "las 21 frases del ejemplo se mantienen juntas en desarrollo.",
        f"- SHA-256 del CSV: `{informe['dataset']['sha256_csv']}`.",
        f"- Semántica: {informe['dataset']['semantica']}.",
        f"- Ruido: funciones deterministas con semilla `{informe['dataset']['semilla_ruido']}`.",
        "- Los umbrales no se calibran con el conjunto de prueba. "
        "Las correcciones del ciclo actual "
        "se basaron únicamente en errores de desarrollo; el conjunto de prueba se evaluó después.",
        "",
        "## Métricas (limpio frente a ruidoso)",
        "",
        _tabla_metricas(informe),
        "",
        "Los intervalos de recall y precisión de emergencia son Wilson al 95 %; F1 macro, F1 "
        "de menciones y latencias usan bootstrap percentil al 95 %. Los intervalos reflejan "
        "incertidumbre muestral dentro de este corpus sintético; no son intervalos clínicos.",
        "",
        "### Caída por ruido en recall de emergencia",
        "",
    ]
    for split in ("desarrollo", "prueba"):
        limpio = informe["runs"][f"{split}:limpio"]["metricas"]["emergency"]["recall"]
        ruidoso = informe["runs"][f"{split}:ruidoso"]["metricas"]["emergency"]["recall"]
        secciones.append(
            f"- {split}: {_porcentaje(limpio)} limpio a {_porcentaje(ruidoso)} ruidoso "
            f"({(ruidoso - limpio) * 100:+.2f} puntos porcentuales)."
        )
    secciones.extend(["", "## Matrices de confusión", ""])
    for split in ("desarrollo", "prueba"):
        for modo in ("limpio", "ruidoso"):
            metricas = informe["runs"][f"{split}:{modo}"]["metricas"]
            secciones.extend(
                [
                    f"### {split.capitalize()} — {modo}",
                    "",
                    _tabla_confusion(metricas),
                    "",
                ]
            )
    secciones.extend(
        [
            "## Resultados por categoría",
            "",
            "Las categorías se calculan sobre cada split/modo para identificar concentraciones "
            "de error; los casos no se reponderan.",
            "",
        ]
    )
    for split in ("desarrollo", "prueba"):
        resultados = informe["runs"][f"{split}:limpio"]["metricas"]["errors_by_category"]
        secciones.extend(
            [
                f"### {split.capitalize()} — texto limpio",
                "",
                "| Categoría | Casos | Niveles incorrectos | Falsos negativos de emergencia |",
                "|---|---:|---:|---:|",
            ]
        )
        for categoria, valores in sorted(resultados.items()):
            secciones.append(
                f"| {categoria} | {valores['casos']} | {valores['niveles_incorrectos']} | "
                f"{valores['falsos_negativos']} |"
            )
        secciones.append("")
    errores = informe["falsos_negativos_emergencia"]
    secciones.extend(
        [
            "## Todos los falsos negativos de emergencia",
            "",
            f"Total en las cuatro evaluaciones (desarrollo/prueba × limpio/ruidoso): "
            f"**{len(errores)}**.",
            "No se ocultaron ni se descartaron errores. La traza enumera menciones, capa de "
            "extracción, confianza, aserción, ambigüedades y reglas de riesgo.",
            "",
        ]
    )
    if errores:
        for error in errores:
            secciones.extend(
                [
                    f"### {error['id']} — {error['split']} / {error['modo']}",
                    "",
                    f"- Categoría: {error['categoria']}. "
                    f"Nivel esperado: {error['nivel_esperado']}; "
                    f"predicho: {error['nivel_predicho']}.",
                    f"- Texto evaluado: `{error['texto_evaluado']}`",
                    f"- Menciones esperadas: "
                    f"`{json.dumps(error['menciones_esperadas'], ensure_ascii=False)}`",
                    f"- Menciones detectadas: "
                    f"`{json.dumps(error['menciones_detectadas'], ensure_ascii=False)}`",
                    f"- Traza de extracción: "
                    f"`{json.dumps(error['traza_extraccion'], ensure_ascii=False)}`",
                    f"- Ambigüedades: `{json.dumps(error['ambiguedades'], ensure_ascii=False)}`",
                    f"- Traza de riesgo: `{json.dumps(error['traza_riesgo'], ensure_ascii=False)}`",
                    "",
                ]
            )
    else:
        secciones.extend(["No hubo falsos negativos en estos cuatro pases.", ""])
    secciones.extend(["## Limitaciones y alcance", "", LIMITACIONES, ""])
    return "\n".join(secciones)


def _crear_notebook(informe: dict[str, Any]) -> dict[str, Any]:
    resumen = [
        "| Split | Texto | Recall emergencia | Precisión emergencia | F1 macro | F1 menciones |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for _clave, resultado in informe["runs"].items():
        metricas = resultado["metricas"]
        resumen.append(
            f"| {resultado['split']} | {resultado['modo']} | "
            f"{_porcentaje(metricas['emergency']['recall'])} | "
            f"{_porcentaje(metricas['emergency']['precision'])} | "
            f"{_porcentaje(metricas['macro_f1'])} | "
            f"{_porcentaje(metricas['mentions']['f1'])} |"
        )
    matriz_cells = []
    for clave in ("prueba:limpio", "prueba:ruidoso"):
        metricas = informe["runs"][clave]["metricas"]
        matriz_cells.extend(
            [
                f"### Matriz de confusión — {clave.replace(':', ' / ')}",
                "",
                _tabla_confusion(metricas),
                "",
            ]
        )
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Evaluación del asistente de triaje\n",
                "\n",
                "Resultados generados con `make eval`. El conjunto de prueba está congelado y no "
                "se usa para ajustar reglas. Los datos son sintéticos y no permiten inferencia "
                "clínica generalizable.\n",
                "\n",
                "## Tabla de resultados\n",
                "\n",
                *[line + "\n" for line in resumen],
                "\n## Matrices de prueba\n\n",
                *[line + "\n" for line in matriz_cells],
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import json\n",
                "from pathlib import Path\n",
                "resultados = json.loads(Path('../reports/evaluacion_resultados.json')\n",
                "                         .read_text(encoding='utf-8'))\n",
                "falsos_negativos = resultados['falsos_negativos_emergencia']\n",
                'print("Falsos negativos de emergencia, todos los pases:",\n',
                "      len(falsos_negativos))\n",
                "for error in falsos_negativos:\n",
                "    print(error['id'], error['split'], error['modo'], error['nivel_predicho'])\n",
            ],
        },
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11+"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def ejecutar(
    *,
    split: str = "todo",
    semilla: int = 20261215,
    bootstrap_rounds: int = 300,
    generar_archivos: bool = True,
) -> dict[str, Any]:
    filas = _leer_casos()
    if split not in {"todo", "desarrollo", "prueba"}:
        raise ValueError(f"Split inválido: {split}")
    base = cargar_base_conocimiento()
    _validar_cobertura_banderas(filas, base)
    filas = [fila for fila in filas if split == "todo" or fila["split"] == split]
    # Warm-up excluido de latencia: carga tokenizadores y reglas, no modelos remotos.
    extraer_menciones("tos", base=base, usar_semantica=False)
    evaluados: dict[str, list[CasoEvaluado]] = {}
    split_names = ("desarrollo", "prueba") if split == "todo" else (split,)
    for nombre_split in split_names:
        for con_ruido in (False, True):
            modo = "ruidoso" if con_ruido else "limpio"
            resultados = [
                _evaluar_fila(
                    fila,
                    base=base,
                    con_ruido=con_ruido,
                    semilla=semilla,
                )
                for fila in filas
                if fila["split"] == nombre_split
            ]
            evaluados[f"{nombre_split}:{modo}"] = resultados

    if split != "todo":
        return {clave: _metricas(resultados) for clave, resultados in evaluados.items()}
    informe = _crear_informe(filas, evaluados, bootstrap_rounds)
    if generar_archivos:
        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
        RESULTS_PATH.write_text(
            json.dumps(informe, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        REPORT_PATH.write_text(_markdown(informe), encoding="utf-8")
        NOTEBOOK_PATH.write_text(
            json.dumps(_crear_notebook(informe), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return informe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split",
        choices=("todo", "desarrollo", "prueba"),
        default="todo",
        help="Permite auditar desarrollo aparte; la evaluación completa genera artefactos.",
    )
    parser.add_argument("--semilla", type=int, default=20261215)
    parser.add_argument("--bootstrap", type=int, default=300)
    args = parser.parse_args()
    informe = ejecutar(
        split=args.split,
        semilla=args.semilla,
        bootstrap_rounds=args.bootstrap,
        generar_archivos=args.split == "todo",
    )
    if args.split == "todo":
        print(f"Informe escrito en {REPORT_PATH}")
        print(f"Falsos negativos totales: {len(informe['falsos_negativos_emergencia'])}")
        for clave, run in informe["runs"].items():
            metrics = run["metricas"]
            print(
                f"{clave}: recall_emergencia={metrics['emergency']['recall']:.3f}, "
                f"precision={metrics['emergency']['precision']:.3f}, "
                f"macro_f1={metrics['macro_f1']:.3f}"
            )
    else:
        for clave, metrics in informe.items():
            print(
                f"{clave}: recall_emergencia={metrics['emergency']['recall']:.3f}, "
                f"precision={metrics['emergency']['precision']:.3f}, "
                f"macro_f1={metrics['macro_f1']:.3f}"
            )


if __name__ == "__main__":
    main()
