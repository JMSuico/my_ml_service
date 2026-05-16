# docker/backend/Dockerfile
FROM python:3.11-slim

# Install system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir gunicorn==23.0.0

# Copy project files
ADD ./backend /app/backend
ADD ./docker  /app/docker
ADD ./research /app/research

# Create static files directory
RUN mkdir -p /app/backend/server/static
