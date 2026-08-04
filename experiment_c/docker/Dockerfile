FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends iproute2 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    torch torchvision

COPY experiment_b /app/experiment_b
COPY experiment_c /app/experiment_c
RUN chmod +x /app/experiment_c/docker/entrypoint.sh

ENTRYPOINT ["/app/experiment_c/docker/entrypoint.sh"]
