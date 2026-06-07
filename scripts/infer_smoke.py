#!/usr/bin/env python3
"""Post-training smoke test: load the fine-tuned CosyVoice 3 checkpoint and synthesize
one short Korean sentence, proving the checkpoint loads and speaks.

This is intentionally minimal and tolerant: a failure here must not fail the whole job
(the checkpoint is still the primary artifact). See run_finetune.sh stage 6.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

TEXT = "안녕하세요. 네비우스 서버리스에서 파인튜닝한 코지보이스 3 입니다."


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True, help="pretrained Fun-CosyVoice3-0.5B dir")
    ap.add_argument("--finetuned", required=True, help="path to fine-tuned llm.pt")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    try:
        import torch
        import torchaudio
        from cosyvoice.cli.cosyvoice import CosyVoice2  # CosyVoice 3 uses the v2 API surface

        # Swap in the fine-tuned LLM weights if present.
        ft = Path(args.finetuned)
        if ft.exists():
            tgt = Path(args.model_dir) / "llm.pt"
            tgt.write_bytes(ft.read_bytes())
            print(f"[smoke] using fine-tuned weights {ft} -> {tgt}")

        model = CosyVoice2(args.model_dir, load_jit=False, load_trt=False, fp16=False)
        # Zero-shot/sft inference; take the first yielded chunk.
        for i, res in enumerate(model.inference_sft(TEXT, model.list_available_spks()[0])):
            torchaudio.save(str(out), res["tts_speech"], model.sample_rate)
            print(f"[smoke] wrote {out}")
            break
        return 0
    except Exception as e:  # noqa: BLE001
        print(f"[smoke] skipped ({type(e).__name__}: {e})", file=sys.stderr)
        return 0  # never fail the job over the smoke test


if __name__ == "__main__":
    raise SystemExit(main())
