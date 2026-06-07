#!/usr/bin/env bash
# Build the training image and push it to Nebius Container Registry.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f nebius/job.env ] && set -a && . nebius/job.env && set +a

: "${NEBIUS_REGISTRY:?set NEBIUS_REGISTRY in nebius/job.env}"
: "${IMAGE:=cosyvoice3-nebius-finetune}"
: "${TAG:=latest}"
REF="${NEBIUS_REGISTRY}/${IMAGE}:${TAG}"

echo "==> docker build ${REF}"
# Pin COSYVOICE_REF=<commit> for full reproducibility.
docker build --platform linux/amd64 -t "${REF}" .

echo "==> authenticate Docker to Nebius Container Registry"
# Nebius CLI configures a docker credential helper; see https://docs.nebius.com/container-registry
nebius container registry configure-docker 2>/dev/null || \
  echo "   (if this fails, run: nebius iam get-access-token | docker login ${NEBIUS_REGISTRY%%/*} -u iam --password-stdin)"

echo "==> docker push ${REF}"
docker push "${REF}"
echo "==> pushed ${REF}"
