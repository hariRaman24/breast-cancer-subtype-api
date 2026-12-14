FROM python:3.12-slim

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-shotgun.txt /app/backend/
RUN python -m pip install --no-cache-dir -r /app/backend/requirements.txt \
    && python -m venv /opt/shotgun \
    && /opt/shotgun/bin/pip install --no-cache-dir -r /app/backend/requirements-shotgun.txt

COPY *.py microbiome_knowledge_base.json /app/backend/
COPY model_data /app/backend/model_data
COPY oncosubtype-assets.tar.gz /tmp/oncosubtype-assets.tar.gz
RUN mkdir -p /app/release \
    && tar -xzf /tmp/oncosubtype-assets.tar.gz -C /app/release --no-same-owner \
    && cp -a /app/release/model_data/. /app/backend/model_data/ \
    && mv /app/release/frontend /app/frontend \
    && rm -rf /app/release /tmp/oncosubtype-assets.tar.gz

ENV ONCO_SHOTGUN_PYTHON=/opt/shotgun/bin/python \
    ONCO_FRONTEND_DIR=/app/frontend \
    ONCO_PUBLIC_HOST=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
EXPOSE 7860
WORKDIR /app/backend
CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port ${PORT:-7860}"]
