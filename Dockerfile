FROM python:3.10-slim AS base

WORKDIR /app

# dependencies بتاعة OpenCV
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# تحميل الموديل أثناء build
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"


# ================= FINAL IMAGE =================
FROM python:3.10-slim

WORKDIR /app

COPY --from=base /usr/local/lib/python3.10 /usr/local/lib/python3.10
COPY --from=base /usr/local/bin /usr/local/bin

COPY . .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]