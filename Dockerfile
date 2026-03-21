# Dockerfile

# 1️⃣ استخدم Python 3.10 official image
FROM python:3.10-slim

# 2️⃣ اعمل working directory
WORKDIR /app

# 3️⃣ انسخ ملفات المشروع
COPY requirements.txt .
COPY main.py .


# 4️⃣ ثبت المكتبات
RUN pip install --no-cache-dir -r requirements.txt

# 5️⃣ افتح البورت 8000
EXPOSE 8000

# 6️⃣ أمر التشغيل
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]