FROM python:3.12-slim-bookworm

ENV TESSDATA_PREFIX=/usr/share/tesseract-ocr/5/tessdata \
    OMP_THREAD_LIMIT=1 \
    OPENBLAS_NUM_THREADS=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng=1:4.1.0-2 \
        fonts-dejavu-core fonts-liberation fonts-noto-core \
    && printf '7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2  %s/eng.traineddata\n' "$TESSDATA_PREFIX" | sha256sum -c - \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY core/requirements.txt ./core/requirements.txt
# Keep the Tesseract engine from the pinned tesserocr wheel, as in the blind tests.
RUN python -m pip install --no-cache-dir --only-binary=:all: -r core/requirements.txt
COPY --chmod=644 core/*.py ./core/
COPY --chmod=644 data/colorcard.mard-221.json data/LICENSE.mard-221.txt ./data/
RUN chmod -R a+rX /app/core /app/data

USER 65534:65534
EXPOSE 8765
CMD ["python", "-B", "-m", "core.server", "--host", "0.0.0.0", "--palette", "mard-221", "--allow-origin", "https://shisanyue950901-beep.github.io"]
