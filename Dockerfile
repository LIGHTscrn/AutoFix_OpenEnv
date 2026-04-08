# Dockerfile for AutoFix OpenEnv
# Builds a containerized environment for Hugging Face Spaces

FROM python:3.11-slim

# Labels for Hugging Face Spaces
LABEL openenv=true
LABEL description="AutoFix Agent: AI-powered autonomous agent environment for real-world tasks"
LABEL version="0.1.0"

# Set working directory
WORKDIR /app

# Install system dependencies (minimal for vcpu=2, memory=8gb)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY src/ ./src/
COPY app.py .
COPY inference.py .
COPY openenv.yaml .
COPY setup.py .

# Install the package
RUN pip install -e .

# Create necessary directories
RUN mkdir -p /app/logs

# Environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PORT=7860

# Expose port
EXPOSE 7860

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:7860/health || exit 1

# Default command - run FastAPI app
CMD ["python", "app.py"]
