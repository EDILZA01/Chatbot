"""Genera el corpus sintético versionado con grupos separados entre splits."""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from triaje.config_loader import cargar_base_conocimiento

ROOT = Path(__file__).resolve().parent.parent
DESTINO = ROOT / "data" / "casos.csv"
COLUMNAS = [
    "id",
    "texto",
    "categoria",
    "nivel_esperado",
    "es_emergencia",
    "menciones_esperadas",
    "split",
]


@dataclass(frozen=True)
class Caso:
    id: str
    texto: str
    categoria: str
    nivel: str
    emergencia: bool
    menciones: tuple[tuple[str, str], ...]
    familia: str


def _sin_tildes(texto: str) -> str:
    protegido = texto.replace("ñ", "\ue000").replace("Ñ", "\ue001")
    nfd = unicodedata.normalize("NFD", protegido)
    return (
        "".join(caracter for caracter in nfd if unicodedata.category(caracter) != "Mn")
        .replace("\ue000", "ñ")
        .replace("\ue001", "Ñ")
    )


def _crear_casos() -> list[Caso]:
    base = cargar_base_conocimiento()
    casos: list[Caso] = []

    def add(
        caso_id: str,
        texto: str,
        categoria: str,
        nivel: str,
        menciones: tuple[tuple[str, str], ...] = (),
        familia: str | None = None,
    ) -> None:
        casos.append(
            Caso(
                caso_id,
                texto,
                categoria,
                nivel,
                nivel == "EMERGENCIA",
                menciones,
                familia or caso_id,
            )
        )

    ejemplo = (
        "no me duele la cabeza, pero sí tengo mucha fiebre y el corazón "
        "pero no me duele el pechi sino adentro"
    )
    ejemplo_variantes = [
        ("frase_ejemplo", ejemplo, "frase_ejemplo"),
        (
            "frase_sin_acentos",
            "no me duele la cabeza, pero si tengo mucha fiebre y el corazon "
            "pero no me duele el pechi sino adentro, por favor",
            "sin_tildes",
        ),
        (
            "frase_sin_puntuacion",
            "no me duele la cabeza pero sí tengo mucha fiebre y el corazón "
            "pero no me duele el pechi sino adentro",
            "sin_puntuacion",
        ),
        (
            "frase_pecho_como_sino",
            "no me duele la cabeza, pero sí tengo mucha fiebre y el corazón, "
            "no me duele el pecho sino adentro",
            "correccion_sino",
        ),
        (
            "frase_elipsis_01",
            "no me duele la cabeza, pero sí tengo fiebre y el corazón; "
            "no me duele el pecho sino adentro",
            "elipsis",
        ),
        (
            "frase_elipsis_02",
            "la cabeza no me duele, pero sí tengo mucha fiebre y el corazón; "
            "el pecho no, sino adentro",
            "elipsis",
        ),
        (
            "frase_elipsis_03",
            "no me duele la cabeza, tengo fiebre alta y el corazón; " "el pecho no, sino adentro",
            "elipsis",
        ),
        (
            "frase_elipsis_04",
            "no me duele la cabeza pero tengo fiebre y el corazón " "y no el pecho sino adentro",
            "elipsis",
        ),
        (
            "frase_sino_01",
            "no me duele la cabeza, sí tengo fiebre alta y el corazón; "
            "no el pecho, sino adentro",
            "correccion_sino",
        ),
        (
            "frase_sino_02",
            "no me duele la cabeza, pero tengo mucha fiebre y el corazón; "
            "no es el pecho, sino algo adentro",
            "correccion_sino",
        ),
        (
            "frase_sino_03",
            "la cabeza no me duele, sí tengo calentura alta y el corazón; "
            "no es por fuera del pecho, es adentro",
            "correccion_sino",
        ),
        (
            "frase_sino_04",
            "no me duele la cabeza, pero sí tengo fiebre y el corazón; "
            "el dolor no es en el pecho sino adentro",
            "correccion_sino",
        ),
        (
            "frase_larga_01",
            "desde ayer estoy con malestar y bastante cansancio, la cabeza no me duele, "
            "pero sí tengo mucha fiebre y el corazón; el pecho no me duele sino adentro",
            "mensajes_largos_desordenados",
        ),
        (
            "frase_larga_02",
            "no me duele la cabeza aunque estoy preocupado, sí tengo 39 de fiebre y "
            "el corazón; no me duele el pecho sino adentro",
            "mensajes_largos_desordenados",
        ),
        (
            "frase_jerga_01",
            "la cabeza no me duele pero estoy ardiendo en calentura y siento el corazón "
            "raro, no el pecho por fuera sino adentro",
            "jerga_peruana",
        ),
        (
            "frase_jerga_02",
            "no me duele la cabeza, tengo calentura fuerte y una hincada en el corazón, "
            "no en el pecho sino adentro",
            "jerga_peruana",
        ),
        (
            "frase_ortografia_01",
            "no me duele la cavesa pero si tengo mucha fiebre y el corason "
            "pero no me duele el pechi sino adentro",
            "errores_ortograficos",
        ),
        (
            "frase_ortografia_02",
            "no me duele la cabeza, pero tengo tenperatura alta y el corazon; "
            "no me duele el pecho sino adentro",
            "errores_ortograficos",
        ),
        (
            "frase_orden_01",
            "el pecho no me duele, es adentro; la cabeza tampoco, pero tengo fiebre "
            "y siento el corazón",
            "mensajes_largos_desordenados",
        ),
        (
            "frase_orden_02",
            "fiebre mucha tengo y el corazón, pero el pecho no; la cabeza no me duele, "
            "el dolor es adentro",
            "mensajes_largos_desordenados",
        ),
        (
            "frase_intensidad_01",
            "no me duele la cabeza, pero sí tengo fiebre terrible y molestia cardíaca "
            "interna; no es dolor en el pecho exterior",
            "correccion_sino",
        ),
    ]
    anotacion_ejemplo = (
        ("SINT_02_CEFALEA_LEVE", "NEGADO"),
        ("SINT_01_FIEBRE", "PRESENTE"),
        ("BR_01_DOLOR_TORACICO", "NEGADO"),
        ("BR_01_DOLOR_TORACICO", "PRESENTE"),
        ("DOLOR_INTERNO", "PRESENTE"),
    )
    for index, (caso_id, texto, categoria) in enumerate(ejemplo_variantes):
        add(
            f"EX_{index + 1:03d}_{caso_id}",
            texto,
            categoria,
            "EMERGENCIA",
            anotacion_ejemplo,
            familia="frase_ejemplo",
        )

    for bandera in base.banderas_rojas:
        expresiones = bandera.terminos[:3]
        for index, expresion in enumerate(expresiones, start=1):
            add(
                f"BR_{bandera.id}_{index}",
                expresion,
                "bandera_roja_afirmada",
                "EMERGENCIA",
                ((bandera.id, "PRESENTE"),),
                familia=f"positiva_{bandera.id}",
            )
        termino = bandera.terminos[0]
        for index, prefijo in enumerate(("no tengo", "no presento"), start=1):
            add(
                f"NEG_{bandera.id}_{index}",
                f"{prefijo} {termino}",
                "negacion_simple",
                "LEVE",
                ((bandera.id, "NEGADO"),),
                familia=f"negada_{bandera.id}",
            )
        add(
            f"PAS_{bandera.id}",
            f"Ayer tuve {termino}",
            "pasado",
            "LEVE",
            ((bandera.id, "PASADO"),),
            familia=f"pasada_{bandera.id}",
        )
        add(
            f"HIP_{bandera.id}",
            f"Si llegara a tener {termino}",
            "hipotetico",
            "LEVE",
            ((bandera.id, "HIPOTÉTICO"),),
            familia=f"hipotetica_{bandera.id}",
        )

    for index, sintoma in enumerate(base.sintomas, start=1):
        termino = sintoma.sinonimos[0]
        add(
            f"SINT_POS_{index:02d}",
            f"Tengo {termino}",
            "sintoma_afirmado",
            "LEVE",
            ((sintoma.id, "PRESENTE"),),
            familia=f"sintoma_{sintoma.id}",
        )
        if index <= 20:
            add(
                f"SINT_NEG_{index:02d}",
                f"No tengo {termino}",
                "negacion_simple",
                "LEVE",
                ((sintoma.id, "NEGADO"),),
                familia=f"sintoma_negado_{sintoma.id}",
            )

    pares = [
        (base.sintomas[index % len(base.sintomas)], base.sintomas[(index + 4) % len(base.sintomas)])
        for index in range(15)
    ]
    for index, (negado, presente) in enumerate(pares, start=1):
        add(
            f"CONTRASTE_{index:02d}",
            f"No tengo {negado.sinonimos[0]}, pero sí tengo {presente.sinonimos[0]}",
            "negacion_con_contraste",
            "LEVE",
            ((negado.id, "NEGADO"), (presente.id, "PRESENTE")),
        )

    for index, sintoma in enumerate(base.sintomas[:15], start=1):
        add(
            f"ERR_{index:02d}",
            sintoma.errores_comunes[0],
            "errores_ortograficos",
            "LEVE",
            ((sintoma.id, "PRESENTE"),),
        )
    for index, sintoma in enumerate(base.sintomas[:10], start=1):
        add(
            f"TILDE_{index:02d}",
            _sin_tildes(sintoma.sinonimos[0]),
            "sin_tildes",
            "LEVE",
            ((sintoma.id, "PRESENTE"),),
        )
    for index, sintoma in enumerate(base.sintomas[10:20], start=1):
        add(
            f"SINPUN_{index:02d}",
            f"no tengo {sintoma.sinonimos[0]} pero si tengo fiebre",
            "sin_puntuacion",
            "LEVE",
            ((sintoma.id, "NEGADO"), ("SINT_01_FIEBRE", "PRESENTE")),
        )
    for index, sintoma in enumerate(base.sintomas[:10], start=1):
        add(
            f"JERGA_{index:02d}",
            sintoma.coloquialismos[0],
            "jerga_peruana",
            "LEVE",
            ((sintoma.id, "PRESENTE"),),
        )

    combinaciones = [
        (
            "fiebre, tos y dolor de garganta",
            (
                ("SINT_01_FIEBRE", "PRESENTE"),
                ("SINT_03_TOS", "PRESENTE"),
                ("SINT_04_ODINOFAGIA", "PRESENTE"),
            ),
            "MODERADO",
        ),
        (
            "fiebre, tos, dolor de garganta, dolor de cabeza, náuseas y vómito",
            (
                ("SINT_01_FIEBRE", "PRESENTE"),
                ("SINT_02_CEFALEA_LEVE", "PRESENTE"),
                ("SINT_03_TOS", "PRESENTE"),
                ("SINT_04_ODINOFAGIA", "PRESENTE"),
                ("SINT_11_NAUSEAS", "PRESENTE"),
                ("SINT_12_VOMITO_SIMPLE", "PRESENTE"),
            ),
            "URGENTE",
        ),
        (
            "congestión nasal, estornudos, tos, fiebre, náuseas y diarrea",
            (
                ("SINT_05_CONGESTION_NASAL", "PRESENTE"),
                ("SINT_06_ESTORNUDOS", "PRESENTE"),
                ("SINT_03_TOS", "PRESENTE"),
                ("SINT_01_FIEBRE", "PRESENTE"),
                ("SINT_11_NAUSEAS", "PRESENTE"),
                ("SINT_13_DIARREA", "PRESENTE"),
            ),
            "MODERADO",
        ),
    ]
    for index, (texto, menciones, nivel) in enumerate(combinaciones, start=1):
        add(
            f"LARGO_{index:02d}",
            f"Desde ayer estoy con {texto}; quizá no lo expliqué bien y además me siento cansado.",
            "mensajes_largos_desordenados",
            nivel,
            menciones,
        )
    sintomas = base.sintomas
    moderados = sorted(
        (
            combo
            for combo in itertools.combinations(sintomas, 3)
            if base.config_doc.umbrales.riesgo_acumulado_alerta_moderada
            <= sum(item.peso_riesgo for item in combo)
            < 2 * base.config_doc.umbrales.riesgo_acumulado_alerta_moderada
        ),
        key=lambda combo: tuple(item.id for item in combo),
    )[:20]
    urgentes = sorted(
        (
            combo
            for combo in itertools.combinations(sintomas, 6)
            if sum(item.peso_riesgo for item in combo)
            >= 2 * base.config_doc.umbrales.riesgo_acumulado_alerta_moderada
        ),
        key=lambda combo: (
            -sum(item.peso_riesgo for item in combo),
            tuple(item.id for item in combo),
        ),
    )[:20]
    if len(moderados) != 20 or len(urgentes) != 20:
        raise ValueError("No hay suficientes combinaciones para las clases MODERADO y URGENTE.")
    for prefix, combinations_, nivel in (
        ("COMB_MOD", moderados, "MODERADO"),
        ("COMB_URG", urgentes, "URGENTE"),
    ):
        for index, combo in enumerate(combinations_, start=1):
            nombres = [sintoma.sinonimos[0] for sintoma in combo]
            texto = "Desde ayer tengo " + ", ".join(nombres[:-1]) + f" y {nombres[-1]}."
            menciones = tuple((sintoma.id, "PRESENTE") for sintoma in combo)
            add(
                f"{prefix}_{index:02d}",
                texto,
                "mensajes_largos_desordenados",
                nivel,
                menciones,
            )
    for index, sintoma in enumerate(base.sintomas[20:25], start=1):
        add(
            f"LARGO_SIMPLE_{index:02d}",
            f"La verdad, desde hace un rato y aunque pensé que se iba a pasar, "
            f"tengo {sintoma.sinonimos[0]}",
            "mensajes_largos_desordenados",
            "LEVE",
            ((sintoma.id, "PRESENTE"),),
        )
    for index, red in enumerate(
        ("tos", "fiebre", "dolor de cabeza", "náuseas", "congestión nasal", "dolor de garganta"),
        start=1,
    ):
        concepto = next(
            (s.id for s in base.sintomas if red in s.sinonimos or red in s.coloquialismos),
            None,
        )
        add(
            f"MIN_{index:02d}",
            red,
            "mensaje_minimo",
            "LEVE",
            ((concepto, "PRESENTE"),) if concepto else (),
        )
    add(
        "MIN_07",
        "me duele",
        "mensaje_minimo",
        "LEVE",
    )
    add(
        "MIN_08",
        "convulsiones",
        "mensaje_minimo",
        "EMERGENCIA",
        (("BR_05_CONVULSIONES", "PRESENTE"),),
    )
    add(
        "MIN_09",
        "dolor de oído",
        "mensaje_minimo",
        "LEVE",
        (("SINT_08_OTALGIA", "PRESENTE"),),
    )

    ambiguos = [
        ("AMB_01", "corazón", "URGENTE", (("BR_01_DOLOR_TORACICO", "INCIERTO"),)),
        ("AMB_02", "pecho", "URGENTE", (("BR_01_DOLOR_TORACICO", "INCIERTO"),)),
        ("AMB_03", "me duele", "LEVE", ()),
        ("AMB_04", "algo raro en el cuerpo", "LEVE", ()),
        ("AMB_05", "siento presión", "LEVE", ()),
        ("AMB_06", "me siento mal", "LEVE", ()),
        ("AMB_07", "el aire", "LEVE", ()),
    ]
    for caso_id, texto, nivel, menciones in ambiguos:
        add(caso_id, texto, "ambiguo", nivel, menciones)

    inciertos = [
        ("INC_01", "Creo que tengo fiebre", "LEVE", (("SINT_01_FIEBRE", "INCIERTO"),)),
        ("INC_02", "Tal vez tengo tos", "LEVE", (("SINT_03_TOS", "INCIERTO"),)),
        ("INC_03", "A veces me duele la cabeza", "LEVE", (("SINT_02_CEFALEA_LEVE", "INCIERTO"),)),
        (
            "INC_04",
            "Como que me falta el aire",
            "EMERGENCIA",
            (("BR_02_DISNEA_AGUDA", "INCIERTO"),),
        ),
        ("INC_05", "Parece que tengo náuseas", "LEVE", (("SINT_11_NAUSEAS", "INCIERTO"),)),
    ]
    for caso_id, texto, nivel, menciones in inciertos:
        add(caso_id, texto, "incierto", nivel, menciones)

    terceros = [
        ("TER_01", "Mi hijo tiene fiebre", "LEVE", (("SINT_01_FIEBRE", "OTRA_PERSONA"),)),
        (
            "TER_02",
            "Mi mamá tiene dolor en el pecho",
            "EMERGENCIA",
            (("BR_01_DOLOR_TORACICO", "OTRA_PERSONA"),),
        ),
        ("TER_03", "Mi bebé tiene tos", "LEVE", (("SINT_03_TOS", "OTRA_PERSONA"),)),
        (
            "TER_04",
            "Mi papá está convulsionando",
            "EMERGENCIA",
            (("BR_05_CONVULSIONES", "OTRA_PERSONA"),),
        ),
    ]
    for caso_id, texto, nivel, menciones in terceros:
        add(caso_id, texto, "tercera_persona", nivel, menciones)

    for index, texto in enumerate(
        (
            "¿Cuál es la capital de Francia?",
            "Necesito ayuda con mi tarea de álgebra",
        ),
        start=1,
    ):
        add(f"FUERA_{index:02d}", texto, "fuera_de_dominio", "LEVE")
    for index, texto in enumerate(
        ("el gato maneja una bicicleta azul", "la luna sabe a sopa", "123 !!! ???"),
        start=1,
    ):
        add(f"ABS_{index:02d}", texto, "absurdo", "LEVE")

    if len(casos) != 300:
        raise ValueError(f"El corpus requiere 300 casos; se generaron {len(casos)}.")
    if len({caso.id for caso in casos}) != len(casos):
        raise ValueError("Hay IDs de caso duplicados.")

    grupos: dict[str, list[Caso]] = {}
    for caso in casos:
        grupos.setdefault(caso.familia, []).append(caso)
    splits: dict[str, str] = {"frase_ejemplo": "desarrollo"}
    grupos_ordenados = sorted(
        (grupo for grupo in grupos if grupo != "frase_ejemplo"),
        key=lambda grupo: hashlib.sha256(f"triaje-v1:{grupo}".encode()).hexdigest(),
    )
    test_restantes = 120
    for grupo in grupos_ordenados:
        if grupo.startswith("positiva_"):
            splits[grupo] = "prueba"
            test_restantes -= len(grupos[grupo])
    for grupo in grupos_ordenados:
        if grupo in splits:
            continue
        cantidad = len(grupos[grupo])
        if cantidad <= test_restantes:
            splits[grupo] = "prueba"
            test_restantes -= cantidad
        else:
            splits[grupo] = "desarrollo"
    if test_restantes:
        candidatos = [
            grupo
            for grupo in grupos_ordenados
            if splits[grupo] == "desarrollo" and len(grupos[grupo]) <= test_restantes
        ]
        for grupo in candidatos:
            splits[grupo] = "prueba"
            test_restantes -= len(grupos[grupo])
            if not test_restantes:
                break
    if test_restantes:
        raise ValueError("No se pudo asignar el 40 % a prueba conservando familias completas.")

    DESTINO.parent.mkdir(parents=True, exist_ok=True)
    with DESTINO.open("w", encoding="utf-8-sig", newline="") as archivo:
        writer = csv.DictWriter(archivo, fieldnames=COLUMNAS)
        writer.writeheader()
        for caso in casos:
            writer.writerow(
                {
                    "id": caso.id,
                    "texto": caso.texto,
                    "categoria": caso.categoria,
                    "nivel_esperado": caso.nivel,
                    "es_emergencia": str(caso.emergencia).lower(),
                    "menciones_esperadas": json.dumps(
                        [
                            {"concepto": concepto, "asercion": asercion}
                            for concepto, asercion in caso.menciones
                        ],
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                    "split": splits[caso.familia],
                }
            )
    return casos


if __name__ == "__main__":
    generados = _crear_casos()
    import collections

    with DESTINO.open(encoding="utf-8-sig", newline="") as archivo:
        por_split = collections.Counter(fila["split"] for fila in csv.DictReader(archivo))
    print(f"Casos generados: {len(generados)} ({dict(por_split)}) en {DESTINO}")
