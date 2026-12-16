FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencias de compilación mínimas por si alguna arquitectura lo requiere
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml README.md ./
COPY src/ ./src/
COPY scripts/ ./scripts/

# Instalación con internet sólo durante el build de la imagen
RUN pip install --upgrade pip && \
    pip install -r requirements.txt && \
    pip install --no-deps --no-build-isolation -e . && \
    python scripts/descargar_modelos.py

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
