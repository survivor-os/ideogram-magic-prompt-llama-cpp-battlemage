# Ideogram 4.6 Magic Prompt on an Intel Arc GPU: ComfyUI (PyTorch XPU) and llama.cpp (Vulkan) in one image.
FROM ubuntu:24.04

ARG COMFYUI_VERSION=v0.50.0
ARG LLAMA_VERSION=b13079
ARG TORCH_VERSION=2.14.1
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1

# Intel compute runtime for PyTorch, Mesa for Vulkan
RUN apt-get update \
 && apt-get install -y --no-install-recommends software-properties-common ca-certificates curl git gpg-agent \
 && add-apt-repository -y ppa:kobuk-team/intel-graphics \
 && apt-get install -y --no-install-recommends \
      python3 python3-venv libze1 libze-intel-gpu1 intel-opencl-icd \
      libvulkan1 mesa-vulkan-drivers vulkan-tools libgomp1 libgl1 libegl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /venv
ENV PATH=/venv/bin:$PATH
RUN pip install "torch==${TORCH_VERSION}" torchvision --index-url https://download.pytorch.org/whl/xpu

RUN git clone --depth 1 --branch "${COMFYUI_VERSION}" https://github.com/Comfy-Org/ComfyUI.git /comfyui \
 && pip install -r /comfyui/requirements.txt gguf==0.19.0

RUN mkdir -p /opt/llama \
 && curl -fsSL "https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_VERSION}/llama-${LLAMA_VERSION}-bin-ubuntu-vulkan-x64.tar.gz" \
    | tar -xz -C /opt/llama --strip-components=1 \
 && test -x /opt/llama/llama-server && test -x /opt/llama/llama-quantize

COPY magic.py build_gguf.py /app/
ENV MAGIC_PROMPT_HOME=/data
RUN mkdir -p /data
WORKDIR /data
ENTRYPOINT ["python", "/app/magic.py"]
