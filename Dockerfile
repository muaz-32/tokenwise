FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/opt/models \
    DATA_DIR=/tmp/tokenwise \
    EMBED_BATCH_SIZE=1 \
    EMBED_THREADS=1

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake the embedding model into the image so cold starts don't download it.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')" \
    && chmod -R a+rX /opt/models

COPY app ./app
COPY evals ./evals

# Runs as uid 1000 (what Hugging Face Spaces expects). Listens on $PORT when the
# host sets one (Render, Koyeb, Cloud Run), else 7860 (Hugging Face).
RUN useradd -m -u 1000 user
USER user
EXPOSE 7860
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860} --proxy-headers --forwarded-allow-ips '*'"]
