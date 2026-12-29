FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends default-jre-headless make procps \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir -e ".[dev,dashboard]"
CMD ["make", "test", "demo"]
