#!/bin/sh
# Start the API in the background and the UI in the foreground (one container).
set -e
mkdir -p "${DATA_DIR:-./data}"

uvicorn backend.main:app --host 127.0.0.1 --port 8000 &

# wait until the API answers (max ~60 s)
python - <<'PY'
import time, urllib.request
for _ in range(60):
    try:
        urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2)
        break
    except Exception:
        time.sleep(1)
PY

exec streamlit run frontend/app.py \
    --server.port "${PORT:-7860}" \
    --server.address 0.0.0.0 \
    --server.headless true \
    --server.enableXsrfProtection false \
    --server.enableCORS false \
    --browser.gatherUsageStats false
