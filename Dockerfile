FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y python3 python3-pip && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .

RUN pip3 install --no-cache-dir \
    numpy \
    scikit-learn \
    umap-learn \
    xgboost \
    torch torchvision --index-url https://download.pytorch.org/whl/cu124

CMD ["python3", "04_matmul_cpu.py"]
