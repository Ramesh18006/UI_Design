FROM python:3.11-slim

# System libraries for OpenCV, EasyOCR, and headless Chromium UI screenshots
RUN apt-get update && apt-get install -y --no-install-recommends \
    chromium \
    fonts-liberation \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only PyTorch first to keep the Hugging Face image small and fast
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install application dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy PenPix application code and trained YOLOv8 weights
COPY app.py db.py step5_sketch_to_ui.py ./
COPY templates ./templates
COPY static ./static
COPY data/prepared/models/drawx_detector/weights/best.pt ./data/prepared/models/drawx_detector/weights/best.pt

# Ensure writable runtime directories for Hugging Face non-root user
RUN mkdir -p /app/data/sessions /app/data/uploads /app/data/prepared/easyocr_models && \
    chmod -R 777 /app/data

ENV PORT=7860
ENV PYTHONUNBUFFERED=1
ENV PRELOAD_YOLO=1
ENV MPLCONFIGDIR=/tmp/matplotlib
ENV YOLO_CONFIG_DIR=/tmp/ultralytics

EXPOSE 7860

CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "1", "--threads", "4", "--timeout", "180", "--preload", "app:app"]
