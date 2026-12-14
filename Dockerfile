FROM python:3.11-slim

WORKDIR /app

# ffmpeg & flac cho /detect/voice (pydub + SpeechRecognition), libglib2.0-0 cho OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    flac \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY python-ai/requirements-deploy.txt /app/python-ai/requirements-deploy.txt
RUN pip install --no-cache-dir -r /app/python-ai/requirements-deploy.txt

COPY config /app/config
COPY models /app/models
COPY python-ai /app/python-ai

ENV PYTHONUNBUFFERED=1
ENV PORT=7860

EXPOSE 7860

CMD ["python", "python-ai/app.py"]
