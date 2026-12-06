# Image de l'application Bug Predictor (interface + API), issue #19.
#   docker build -t bug-predictor .
#   docker run --rm -p 8000:8000 bug-predictor      puis ouvrir http://localhost:8000
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# XGBoost a besoin de la bibliothèque OpenMP (absente de l'image slim).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY data/ data/
COPY utils/ utils/
COPY core/ core/
COPY pipeline/ pipeline/
COPY app/ app/
COPY interface/ interface/
COPY models/ models/

# Le conteneur ne tourne pas en root.
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "2", "interface.app:create_app()"]
