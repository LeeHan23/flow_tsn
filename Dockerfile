FROM python:3.11-slim

WORKDIR /app

# libgl1/libglib2.0-0: runtime shared libs opencv-python needs but doesn't vendor.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api.py models.py transforms.py ./
COPY ops/ ./ops/
# Only the checkpoint api.py actually serves by default -- check_point/ as a
# whole holds every epoch from every campaign (~14GB), not a deployable asset.
# Baking in a different one requires editing this line (or skip it and
# bind-mount check_point/ + set FLOW_CHECKPOINT at `docker run` time instead).
COPY check_point/seeded42_flow_model_best.pth.tar ./check_point/seeded42_flow_model_best.pth.tar

EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
