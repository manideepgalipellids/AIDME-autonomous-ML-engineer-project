# Single-container image for the public demo (Hugging Face Spaces, Docker SDK).
# Runs the FastAPI backend on 127.0.0.1:8000 and the Streamlit UI on port 7860.
# For local development with PostgreSQL use docker-compose.yml instead.
FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face runs containers as user 1000
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .
RUN chmod +x scripts/start_demo.sh

USER user
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/user \
    DEMO_MODE=1 \
    API_URL=http://127.0.0.1:8000 \
    DATA_DIR=/home/user/app/data \
    DATABASE_URL=sqlite:////home/user/app/data/aidme.db \
    MLFLOW_TRACKING_URI=sqlite:////home/user/app/data/mlflow.db \
    MAX_UPLOAD_MB=10 \
    PIPELINE_ENGINE=langgraph

EXPOSE 7860
CMD ["scripts/start_demo.sh"]
