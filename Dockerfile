# Dockerfile for deploying this backend to Hugging Face Spaces (free tier).
# HF Spaces' Docker runtime expects the app to listen on port 7860 -- this
# is a platform convention, not a FastAPI requirement, so don't change it
# unless you're deploying elsewhere.

FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 7860

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]
