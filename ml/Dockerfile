FROM nvidia/cuda:12.1.0-cudnn8-devel-ubuntu22.04

# 基本パッケージ
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    git \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# Pythonコマンド有効化
RUN ln -s /usr/bin/python3 /usr/bin/python

WORKDIR /app

# Pytorch
RUN pip install --no-cache-dir \
    torch torchvision --index-url https://download.pytorch.org/whl/cu121

# その他の必要なPythonパッケージ
RUN pip install --no-cache-dir \
    pillow \
    numpy \
    tqdm \
    ftfy \
    regex \
    polars \
    faiss-gpu

# # CLIP
# RUN pip install git+https://github.com/openai/CLIP.git

# Triplet Loss
RUN pip install torch \
    torchvision \
    torchaudio \
    --index-url https://download.pytorch.org/whl/cu121

# Golang
RUN apt-get update && apt-get install -y \
    golang-go \
    libopencv-core-dev \
    libopencv-imgproc-dev \
    libopencv-imgcodecs-dev
# RUN go install gocv.io/x/gocv@latest

CMD ["bash"]