# CosyVoice 3 fine-tuning image for Nebius Serverless AI Jobs.
# Single-node, single-GPU. Base image ships CUDA 12.1 + cuDNN9 + PyTorch 2.4.1.
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    WORKDIR=/workspace
WORKDIR /workspace

# System deps CosyVoice needs (sox for audio, git for the recursive clone, ffmpeg for resampling).
RUN apt-get update && apt-get install -y --no-install-recommends \
        git git-lfs sox libsox-dev ffmpeg build-essential ca-certificates unzip \
    && rm -rf /var/lib/apt/lists/*

# Clone the upstream CosyVoice training stack.
# Pin a commit (ARG COSYVOICE_REF) for byte-for-byte reproducibility; defaults to main.
ARG COSYVOICE_REF=main
RUN git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git /workspace/CosyVoice \
    && cd /workspace/CosyVoice \
    && git checkout "$COSYVOICE_REF" \
    && git submodule update --init --recursive

# CosyVoice requirements + our extras.
RUN pip install --no-cache-dir -r /workspace/CosyVoice/requirements.txt || true
COPY requirements.txt /workspace/requirements.txt
RUN pip install --no-cache-dir -r /workspace/requirements.txt

# Our orchestration scripts.
COPY scripts/ /workspace/scripts/
RUN chmod +x /workspace/scripts/run_finetune.sh

# Matryoshka of envs the run script reads (all overridable at job submit time).
ENV PYTHONPATH=/workspace/CosyVoice:/workspace/CosyVoice/third_party/Matcha-TTS \
    MODEL_ID=FunAudioLLM/Fun-CosyVoice3-0.5B-2512 \
    DATASET_ID=kresnik/zeroth_korean \
    MAX_TRAIN_UTTS=2000 \
    EPOCHS=2 \
    OUTPUT_DIR=/workspace/outputs

ENTRYPOINT ["bash", "/workspace/scripts/run_finetune.sh"]
