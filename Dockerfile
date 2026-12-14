FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SDL_AUDIODRIVER=dummy

WORKDIR /app

# Dependensi sistem untuk OpenCV, Pygame audio headless, dan healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libsdl2-2.0-0 \
    libsdl2-mixer-2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY .streamlit/ .streamlit/
COPY core/ core/
COPY models/ models/
COPY reports/ reports/
COPY audio/ audio/
COPY app_upload.py .

EXPOSE 8064

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl --fail http://localhost:8064/_stcore/health || exit 1

CMD ["streamlit", "run", "app_upload.py", "--server.address=0.0.0.0", "--server.port=8064", "--server.headless=true"]
