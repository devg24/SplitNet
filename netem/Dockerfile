# One image for both containers. CPU-only PyTorch; tc (iproute2), ping and iperf3 for shaping checks.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends iproute2 iputils-ping iperf3 procps \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir "timm>=1.0.22" numpy pillow
ENV PYTHONPATH=/repo/src HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
WORKDIR /repo
