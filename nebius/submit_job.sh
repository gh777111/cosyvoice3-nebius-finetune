#!/usr/bin/env bash
# Submit the fine-tuning job to Nebius Serverless AI Jobs.
#
# Serverless Jobs are in public preview; the CLI surface may evolve. This script wraps
# the documented `nebius` CLI flow. If a flag drifts, the Nebius console "Create job"
# screen accepts the exact same inputs (image, command, GPU preset, env vars).
# Docs: https://docs.nebius.com  ·  Console: AI Services -> Jobs -> Create job
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f nebius/job.env ] && set -a && . nebius/job.env && set +a

: "${NEBIUS_PROJECT_ID:?set NEBIUS_PROJECT_ID in nebius/job.env}"
: "${HF_TOKEN:?set HF_TOKEN in nebius/job.env}"
: "${NEBIUS_REGISTRY:?set NEBIUS_REGISTRY in nebius/job.env}"
: "${IMAGE:=cosyvoice3-nebius-finetune}"; : "${TAG:=latest}"
: "${GPU_PRESET:=gpu-h100-sxm}"; : "${GPU_COUNT:=1}"
: "${NEBIUS_REGION:=us-central1}"
: "${MAX_TRAIN_UTTS:=2000}"; : "${EPOCHS:=2}"
REF="${NEBIUS_REGISTRY}/${IMAGE}:${TAG}"

echo "==> submitting Serverless Job"
echo "    image:  ${REF}"
echo "    gpu:    ${GPU_COUNT} x ${GPU_PRESET}  (${NEBIUS_REGION})"
echo "    train:  ${MAX_TRAIN_UTTS} utts x ${EPOCHS} epochs"

nebius ai jobs create \
  --project-id "${NEBIUS_PROJECT_ID}" \
  --name "cosyvoice3-ft-$(date +%Y%m%d-%H%M%S)" \
  --region "${NEBIUS_REGION}" \
  --container-image "${REF}" \
  --gpu-preset "${GPU_PRESET}" \
  --gpu-count "${GPU_COUNT}" \
  --env "HF_TOKEN=${HF_TOKEN}" \
  --env "MAX_TRAIN_UTTS=${MAX_TRAIN_UTTS}" \
  --env "EPOCHS=${EPOCHS}" \
  --env "OUTPUT_DIR=/workspace/outputs"

cat <<'EOF'

Submitted. Track it with:
    nebius ai jobs list
    nebius ai jobs logs <job-id> --follow      # logs double as proof of execution

Artifacts (checkpoints, tensorboard, smoke sample) land in /workspace/outputs inside
the job. Mount a Nebius shared filesystem or sync to Object Storage to persist them
beyond the job lifetime (see README "Expected outputs").
EOF
