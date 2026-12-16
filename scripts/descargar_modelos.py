"""Script de descarga única y verificación offline de modelos NLP.

Descarga y almacena localmente:
1. Modelo de spaCy `es_core_news_md`.
2. Modelo de Sentence-Transformers `paraphrase-multilingual-MiniLM-L12-v2`.

Una vez ejecutado durante la instalación, el sistema opera 100 % sin conexión
a internet (`HF_HUB_OFFLINE=1` y `TRANSFORMERS_OFFLINE=1`).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
SPACY_MODEL_NAME = "es_core_news_md"
SPACY_LOCAL_DIR = MODELS_DIR / SPACY_MODEL_NAME
ST_REPO_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
ST_LOCAL_DIR = MODELS_DIR / "paraphrase-multilingual-MiniLM-L12-v2"
MANIFEST_PATH = MODELS_DIR / "manifest.json"


def asegurar_spacy_modelo(force: bool = False) -> Path:
    """Descarga (si falta) y guarda en disco local el modelo de spaCy."""
    import spacy

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    meta_file = SPACY_LOCAL_DIR / "meta.json"

    if meta_file.exists() and not force:
        print(f"[modelos] spaCy ya disponible en caché local: {SPACY_LOCAL_DIR}")
        return SPACY_LOCAL_DIR

    nlp = None
    if not force:
        try:
            nlp = spacy.load(SPACY_MODEL_NAME)
            print(
                f"[modelos] Paquete '{SPACY_MODEL_NAME}' ya instalado; "
                f"exportando a {SPACY_LOCAL_DIR}..."
            )
        except OSError:
            nlp = None

    if nlp is None:
        print(f"[modelos] Descargando modelo spaCy '{SPACY_MODEL_NAME}'...")
        subprocess.run(
            [sys.executable, "-m", "spacy", "download", SPACY_MODEL_NAME],
            check=True,
        )
        nlp = spacy.load(SPACY_MODEL_NAME)

    SPACY_LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    nlp.to_disk(SPACY_LOCAL_DIR)
    print(f"[modelos] Modelo spaCy persistido en: {SPACY_LOCAL_DIR}")
    return SPACY_LOCAL_DIR


def asegurar_sentence_transformer(force: bool = False) -> Path:
    """Descarga (si falta) y guarda en disco local el modelo de embeddings."""
    from sentence_transformers import SentenceTransformer

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    modules_file = ST_LOCAL_DIR / "modules.json"
    config_file = ST_LOCAL_DIR / "config.json"

    if modules_file.exists() and config_file.exists() and not force:
        print(f"[modelos] SentenceTransformer ya disponible en caché local: {ST_LOCAL_DIR}")
        return ST_LOCAL_DIR

    print(f"[modelos] Descargando '{ST_REPO_ID}' hacia {ST_LOCAL_DIR}...")
    model = SentenceTransformer(ST_REPO_ID)
    ST_LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    model.save(str(ST_LOCAL_DIR))
    print(f"[modelos] SentenceTransformer persistido en: {ST_LOCAL_DIR}")
    return ST_LOCAL_DIR


def verificar_carga_offline(*, incluir_semantica: bool = True) -> dict[str, object]:
    """Verifica que los modelos locales carguen y ejecuten inferencia sin red."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import spacy

    if not (SPACY_LOCAL_DIR / "meta.json").exists():
        raise FileNotFoundError(
            f"No se encontró el modelo local de spaCy en {SPACY_LOCAL_DIR}. "
            "Ejecute primero `python scripts/descargar_modelos.py` con conexión."
        )

    nlp = spacy.load(SPACY_LOCAL_DIR)
    doc = nlp("Prueba sintética de verificación local sin internet.")
    if len(doc) == 0:
        raise RuntimeError("El modelo de spaCy cargó pero no tokenizó la oración de prueba.")

    info: dict[str, object] = {
        "verified_at_utc": datetime.now(UTC).isoformat(),
        "offline_verified": True,
        "spacy": {
            "name": SPACY_MODEL_NAME,
            "local_dir": str(SPACY_LOCAL_DIR.relative_to(ROOT_DIR)),
            "tokens_check": len(doc),
        },
    }

    if incluir_semantica:
        from sentence_transformers import SentenceTransformer

        if not (ST_LOCAL_DIR / "modules.json").exists():
            raise FileNotFoundError(
                f"No se encontró el modelo local de Sentence-Transformers en {ST_LOCAL_DIR}. "
                "Ejecute primero `python scripts/descargar_modelos.py` con conexión."
            )

        st_model = SentenceTransformer(str(ST_LOCAL_DIR), local_files_only=True)
        vector = st_model.encode(["dolor en el pecho"], show_progress_bar=False)
        dim = int(vector.shape[1])
        if dim <= 0:
            raise RuntimeError("El modelo Sentence-Transformers devolvió dimensión inválida.")

        info["sentence_transformers"] = {
            "repo_id": ST_REPO_ID,
            "local_dir": str(ST_LOCAL_DIR.relative_to(ROOT_DIR)),
            "embedding_dim": dim,
        }

    return info


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Procesa argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Descarga única y verificación offline de modelos NLP para triaje."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Fuerza la redescarga incluso si los modelos ya existen en models/.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Solo verifica la carga 100 %% offline sin intentar descargas.",
    )
    parser.add_argument(
        "--solo-spacy",
        action="store_true",
        help="Descarga y verifica únicamente el modelo local de spaCy (sin PyTorch/embeddings).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada principal del script."""
    args = parse_args(argv)
    incluir_semantica = not args.solo_spacy

    if not args.verify_only:
        asegurar_spacy_modelo(force=args.force)
        if incluir_semantica:
            asegurar_sentence_transformer(force=args.force)

    info = verificar_carga_offline(incluir_semantica=incluir_semantica)
    MANIFEST_PATH.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[modelos] Verificación OFFLINE exitosa. Manifiesto: {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
