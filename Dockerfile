FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Runtime libs required by opencv-python-headless / numpy on slim Debian
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-inference.txt .
RUN pip install --upgrade pip && pip install -r requirements-inference.txt

COPY config ./config
COPY src/__init__.py ./src/__init__.py
COPY src/api ./src/api
COPY src/data/__init__.py ./src/data/__init__.py
COPY src/data/class_names.py ./src/data/class_names.py
COPY src/evaluation/__init__.py ./src/evaluation/__init__.py
COPY src/evaluation/calibration.py ./src/evaluation/calibration.py
COPY src/prediction ./src/prediction
COPY src/preprocessing ./src/preprocessing
COPY models/saved ./models/saved

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
