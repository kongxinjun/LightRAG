FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends procps curl && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv
COPY src /app
WORKDIR /app
RUN uv pip install --system -e '.[api]' && uv pip install --system hypothesis
