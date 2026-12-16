FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencias ligeras de producción (sin PyTorch/CUDA) y descarga de spaCy cacheadas
COPY requirements-prod.txt ./
COPY scripts/descargar_modelos.py ./scripts/descargar_modelos.py

RUN pip install --upgrade pip && \
    pip install -r requirements-prod.txt && \
    python scripts/descargar_modelos.py --solo-spacy

# Código del paquete (cambios aquí no invalidan la caché de pip ni de modelos)
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-deps --no-build-isolation -e .

# Bloqueo estricto de llamadas externas en tiempo de ejecución (Regla 4)
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

COPY config/ ./config/
COPY app/ ./app/

# Usuario sin privilegios
RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
