FROM python:3.11-slim

WORKDIR /app

# libgl1/libglib2.0-0: runtime shared libs opencv-python needs but doesn't vendor.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api.py models.py transforms.py ./
COPY check_point/ ./check_point/

EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
