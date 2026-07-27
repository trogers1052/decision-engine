# Decision Engine Dockerfile
FROM python:3.12-slim

WORKDIR /app

# Install system dependencies (libpq for psycopg2)
# git is required at build time: both risk-engine and requirements.txt install
# shared libraries from git+https URLs, and pip shells out to git to do it.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    git \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN adduser --disabled-password --gecos "" appuser

# Install risk-engine from local source first (it's a dependency)
COPY risk-engine/ /tmp/risk-engine/
RUN pip install --no-cache-dir /tmp/risk-engine/ && rm -rf /tmp/risk-engine/

# Install remaining dependencies (risk-engine already satisfied)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY decision_engine/ /app/decision_engine/
COPY config/ /app/config/

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

RUN chown -R appuser:appuser /app
USER appuser

# Run the service
HEALTHCHECK --interval=30s --timeout=5s --retries=3 --start-period=15s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/health')"

CMD ["python", "-m", "decision_engine.main"]
