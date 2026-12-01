# Lightweight Python-only production Dockerfile for Panini (FastAPI + Streamlit) — HLLS
FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8501 \
    MODEL_BACKEND=openai_compat \
    MODEL_NAME=hlls/Panini-1 \
    MODEL_API_URL=http://llama-server:8080/v1/chat/completions \
    PANINI_API_URL=http://127.0.0.1:8000

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY backend ./backend
COPY ui ./ui
COPY .streamlit ./.streamlit
COPY eval ./eval
COPY data/eval ./data/eval

EXPOSE 8000 8501
CMD ["sh", "-c", "uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000 & exec streamlit run ui/app.py --server.address 0.0.0.0 --server.port ${PORT:-8501}"]
