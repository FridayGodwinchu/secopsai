# SecOpsAI — Phase 5 Detection API
# Hardened Dockerfile — runs as non-root, no unnecessary packages.
# STRIDE Elevation of Privilege mitigation (RULE-E-002).

FROM python:3.12-slim

# Create non-root user
RUN groupadd -r secopsai && useradd -r -g secopsai secopsai

WORKDIR /app

# Install dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY app/ ./app/
COPY models/ ./models/

# Set ownership to non-root user
RUN chown -R secopsai:secopsai /app

USER secopsai

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
