# CosyVoice 3 fine-tuning on Nebius Serverless AI Jobs

Fine-tune the open-source **[Fun-CosyVoice 3.0 (0.5B)](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512)** text-to-speech model on a **public Korean dataset** ([Zeroth-Korean](https://huggingface.co/datasets/kresnik/zeroth_korean)) using **[Nebius Serverless AI Jobs](https://nebius.com/services/serverless)** — one containerized, run-to-completion GPU job, billed only while it runs.

> Submission for the **Nebius Serverless AI Builders Challenge** · `#NebiusServerlessChallenge`
> Companion write-up: https://moduvoice.com/blog/nebius-serverless-ai-challenge

The whole point of this repo is **reproducibility**: clone it, set three environment variables, run one script, and you get a fine-tuned CosyVoice 3 checkpoint back — without provisioning, configuring, or babysitting a single GPU box.

---

## Why Serverless Jobs (and not a VM)?

Fine-tuning is a textbook **finite workload**: it starts, it runs for a couple of hours, it produces a checkpoint, it ends. Renting a GPU VM for that means you pay for boot, setup, idle, and the inevitable "forgot to shut it down overnight."

Nebius **Serverless AI Jobs** flip the model: you hand it a container image + a GPU type, it provisions on demand, runs to completion, and **releases the GPU automatically** — you're billed only for the time the job actually runs. No driver install, no cluster, no orchestration.

```
                         Nebius Serverless AI Job
 your code  ──build──▶  ┌───────────────────────────────────────┐
 (this repo)  Docker    │  1. download Fun-CosyVoice3-0.5B       │
      │       image     │  2. prepare Zeroth-Korean (public)     │
      ▼                 │  3. extract speech tokens + spk embeds │   checkpoint
 Nebius Container  ───▶ │  4. torchrun fine-tune (LLM stage)     │ ─────────────▶ mounted disk /
 Registry               │  5. smoke-test synthesis               │                object storage
                        └───────────────────────────────────────┘
                              GPU provisioned on submit, freed on exit
```

---

## What you need

- A **Nebius** account (free trial credits available at <https://nebius.com>) and the [`nebius` CLI](https://docs.nebius.com/cli) authenticated.
- A **Hugging Face token** (read) to pull the model + dataset: <https://huggingface.co/settings/tokens>.
- Docker, to build and push the training image to **Nebius Container Registry**.

No secrets are committed to this repo. All credentials are passed at runtime via environment variables (see [`nebius/job.env.example`](nebius/job.env.example)).

---

## Quickstart

```bash
git clone https://github.com/gh777111/cosyvoice3-nebius-finetune.git
cd cosyvoice3-nebius-finetune
cp nebius/job.env.example nebius/job.env      # fill in HF_TOKEN, registry, region

# 1) Build the training image and push to Nebius Container Registry
bash nebius/build_and_push.sh

# 2) Submit the fine-tuning job to Nebius Serverless AI Jobs
bash nebius/submit_job.sh
```

That's it. The job runs [`scripts/run_finetune.sh`](scripts/run_finetune.sh) end to end inside the container.

### Run the exact same pipeline locally (1 GPU)

```bash
docker build -t cosyvoice3-ft .
docker run --gpus all --rm \
  -e HF_TOKEN=hf_xxx \
  -e EPOCHS=2 -e MAX_TRAIN_UTTS=2000 \
  -v $PWD/outputs:/workspace/outputs \
  cosyvoice3-ft
```

---

## What the job does (stages)

[`scripts/run_finetune.sh`](scripts/run_finetune.sh) orchestrates the standard CosyVoice training flow:

| Stage | Script | Output |
|------|--------|--------|
| 0 | `snapshot_download` | `pretrained_models/Fun-CosyVoice3-0.5B/` |
| 1 | [`scripts/prepare_data.py`](scripts/prepare_data.py) | Kaldi-style `wav.scp / text / utt2spk / spk2utt` for train+dev from Zeroth-Korean |
| 2 | CosyVoice `tools/extract_embedding.py` | per-utterance CAMPPlus speaker embeddings |
| 3 | CosyVoice `tools/extract_speech_token.py` | S3 speech tokens |
| 4 | CosyVoice `tools/make_parquet_list.py` | sharded parquet training list |
| 5 | `torchrun cosyvoice/bin/train.py --model llm` | fine-tuned LLM checkpoint |
| 6 | [`scripts/infer_smoke.py`](scripts/infer_smoke.py) | a synthesized `.wav` to verify the checkpoint loads & speaks |

> Stages 2–5 call the upstream [FunAudioLLM/CosyVoice](https://github.com/FunAudioLLM/CosyVoice) tooling that the Docker image clones. Exact flags track upstream; pin a commit in the `Dockerfile` for byte-for-byte reproducibility.

---

## Hardware configuration

| Setting | Value |
|--------|-------|
| GPU | 1 × NVIDIA **H100 80GB** (or H200) |
| vCPU / RAM | 16 vCPU / 200 GB (Nebius preset) |
| Region | `us-central1` (or `eu-north1`) |
| Disk | 100 GB boot + model/data cache |
| Driver/CUDA | provided by the base image (`pytorch/pytorch:2.4.1-cuda12.1-cudnn9`) |

The job is **single-node, single-GPU** — which is exactly what Nebius Serverless Jobs target today (multi-node is on their roadmap). 0.5B fine-tuning fits comfortably on one H100.

---

## Expected outputs

- `outputs/checkpoints/llm.pt` — the fine-tuned CosyVoice 3 LLM checkpoint.
- `outputs/tensorboard/` — training curves.
- `outputs/smoke/sample.wav` — a short synthesized clip from stage 6 (proof the checkpoint works).
- Job logs in the Nebius console (and `nebius` CLI), which double as **proof of execution**.

---

## Approximate runtime & cost

Defaults (`MAX_TRAIN_UTTS=2000`, `EPOCHS=2`) are tuned to be a **cheap, fast, end-to-end demo**, not a SOTA run.

| Phase | ~Time on 1×H100 |
|------|------|
| Model + dataset download | 5–10 min |
| Data prep + token/embedding extraction | 10–15 min |
| Fine-tune (2 epochs, ~2k utts) | 45–75 min |
| **Total** | **~1.5 h** |

At Nebius on-demand **H100 ≈ \$3.85/h**, that's roughly **\$5–7 per full run** (≈ **\$2–4** on preemptible at ~\$2.15/h). A new account's free trial credits — or the challenge's \$100 participation credit — cover many runs. Scale `MAX_TRAIN_UTTS`/`EPOCHS` up for a real fine-tune.

---

## Repo layout

```
.
├── Dockerfile                 # py3.10 + CUDA, clones CosyVoice, installs deps
├── requirements.txt           # extra deps (huggingface_hub, datasets, soundfile)
├── scripts/
│   ├── run_finetune.sh        # container entrypoint: stages 0–6
│   ├── prepare_data.py        # Zeroth-Korean → CosyVoice kaldi-style lists
│   └── infer_smoke.py         # post-train synthesis smoke test
├── nebius/
│   ├── build_and_push.sh      # build image → Nebius Container Registry
│   ├── submit_job.sh          # submit to Nebius Serverless AI Jobs
│   └── job.env.example        # runtime env template (NO secrets)
└── .github/workflows/ci.yml   # shellcheck + python syntax check
```

---

## Limitations & notes

- Nebius **Serverless Jobs/Endpoints are in public preview**; cold-start latency and CLI surface may change — see [Nebius docs](https://docs.nebius.com). The `submit_job.sh` here is a thin, documented wrapper; if a flag drifts, the console "Create job" flow accepts the same image + command.
- Zeroth-Korean is read speech; it's used here for a clean, public, reproducible demo, not to produce a production voice.
- This is an **independent example** and is not affiliated with Alibaba/FunAudioLLM or Nebius.

## License

[MIT](LICENSE). The CosyVoice code and models are licensed by their respective authors ([FunAudioLLM/CosyVoice](https://github.com/FunAudioLLM/CosyVoice), Apache-2.0).

## Acknowledgements

- [FunAudioLLM / CosyVoice](https://github.com/FunAudioLLM/CosyVoice) — the model and training stack.
- [Nebius](https://nebius.com) — Serverless AI Jobs.
- Built by the [모두보이스 (moduvoice)](https://moduvoice.com) team for the Nebius Serverless AI Builders Challenge.
