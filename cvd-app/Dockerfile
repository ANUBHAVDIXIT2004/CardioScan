FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV HF_HOME=/app/.cache/huggingface
ENV TORCH_HOME=/app/.cache/torch
ENV OMP_NUM_THREADS=2
ENV MKL_NUM_THREADS=2

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    libglib2.0-0 libgomp1 && \
    rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt .

RUN pip install --no-cache-dir --upgrade pip

RUN pip install --no-cache-dir torch torchvision

RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ ./backend/

RUN mkdir -p /app/.cache /app/model && \
    chown -R 1000:1000 /app

USER 1000

EXPOSE 7860

CMD ["uvicorn", "app:app", \
     "--app-dir", "backend", \
     "--host", "0.0.0.0", \
     "--port", "7860", \
     "--workers", "1"]