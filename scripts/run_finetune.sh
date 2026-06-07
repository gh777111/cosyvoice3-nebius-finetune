#!/usr/bin/env bash
# Container entrypoint for the Nebius Serverless AI Job.
# Runs the full CosyVoice 3 fine-tune pipeline (stages 0-6) end to end on 1 GPU.
set -euo pipefail

: "${MODEL_ID:=FunAudioLLM/Fun-CosyVoice3-0.5B-2512}"
: "${DATASET_ID:=kresnik/zeroth_korean}"
: "${MAX_TRAIN_UTTS:=2000}"
: "${EPOCHS:=2}"
: "${OUTPUT_DIR:=/workspace/outputs}"
COSY=/workspace/CosyVoice
PRETRAINED=/workspace/pretrained_models/Fun-CosyVoice3-0.5B
export PYTHONPATH="${COSY}:${COSY}/third_party/Matcha-TTS:${PYTHONPATH:-}"

echo "==> Config: model=${MODEL_ID} dataset=${DATASET_ID} max_utts=${MAX_TRAIN_UTTS} epochs=${EPOCHS}"
mkdir -p "${OUTPUT_DIR}"/{checkpoints,tensorboard,smoke}
nvidia-smi || echo "WARN: no GPU visible"

# ---- Stage 0: download model (HF_TOKEN read from env; never baked into the image) ----
echo "==> [0/6] download ${MODEL_ID}"
python - <<PY
import os
from huggingface_hub import snapshot_download
snapshot_download(os.environ["MODEL_ID"], local_dir="${PRETRAINED}",
                  token=os.environ.get("HF_TOKEN"))
PY

# ---- Stage 1: dataset -> kaldi-style lists ----
echo "==> [1/6] prepare data"
python /workspace/scripts/prepare_data.py --out /workspace/data \
    --max-utts "${MAX_TRAIN_UTTS}" --dev-utts 50

# ---- Stages 2-4: speaker embeddings, speech tokens, parquet (upstream CosyVoice tools) ----
for split in train dev; do
  echo "==> [2/6] CAMPPlus speaker embeddings (${split})"
  python "${COSY}/tools/extract_embedding.py" \
      --dir "/workspace/data/${split}" \
      --onnx_path "${PRETRAINED}/campplus.onnx"

  echo "==> [3/6] S3 speech tokens (${split})"
  python "${COSY}/tools/extract_speech_token.py" \
      --dir "/workspace/data/${split}" \
      --onnx_path "${PRETRAINED}/speech_tokenizer_v2.onnx"

  echo "==> [4/6] parquet list (${split})"
  mkdir -p "/workspace/data/${split}/parquet"
  python "${COSY}/tools/make_parquet_list.py" \
      --num_utts_per_parquet 1000 --num_processes 4 \
      --src_dir "/workspace/data/${split}" \
      --des_dir "/workspace/data/${split}/parquet"
done

# ---- Stage 5: fine-tune the LLM stage ----
# Mirrors examples/*/cosyvoice2/run.sh stage 5. Flags track upstream; see repo README note.
echo "==> [5/6] torchrun fine-tune (LLM)"
NUM_GPUS=$(python -c "import torch;print(torch.cuda.device_count() or 1)")
torchrun --nnodes=1 --nproc_per_node="${NUM_GPUS}" \
    "${COSY}/cosyvoice/bin/train.py" \
    --train_engine torch_ddp \
    --config "${COSY}/examples/libritts/cosyvoice2/conf/cosyvoice2.yaml" \
    --train_data /workspace/data/train/parquet/data.list \
    --cv_data    /workspace/data/dev/parquet/data.list \
    --model llm \
    --checkpoint "${PRETRAINED}/llm.pt" \
    --model_dir "${OUTPUT_DIR}/checkpoints" \
    --tensorboard_dir "${OUTPUT_DIR}/tensorboard" \
    --max_epoch "${EPOCHS}" \
    --pin_memory --use_amp

# Symlink the latest checkpoint to a stable name.
LATEST=$(ls -t "${OUTPUT_DIR}/checkpoints"/*.pt 2>/dev/null | head -1 || true)
[ -n "${LATEST}" ] && cp "${LATEST}" "${OUTPUT_DIR}/checkpoints/llm.pt" || echo "WARN: no checkpoint produced"

# ---- Stage 6: smoke-test synthesis ----
echo "==> [6/6] smoke test"
python /workspace/scripts/infer_smoke.py \
    --model_dir "${PRETRAINED}" \
    --finetuned "${OUTPUT_DIR}/checkpoints/llm.pt" \
    --out "${OUTPUT_DIR}/smoke/sample.wav" || echo "WARN: smoke test skipped"

echo "==> DONE. Artifacts in ${OUTPUT_DIR}"
ls -R "${OUTPUT_DIR}" | head -40
