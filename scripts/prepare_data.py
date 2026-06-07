#!/usr/bin/env python3
"""Zeroth-Korean (public, HF) -> CosyVoice kaldi-style training lists.

Downloads a small, capped subset of the public Zeroth-Korean corpus and writes the
four files CosyVoice's data pipeline expects, for both a train/ and dev/ split:

    wav.scp    <utt_id> <abs_wav_path>
    text       <utt_id> <transcript>
    utt2spk    <utt_id> <spk_id>
    spk2utt    <spk_id> <utt_id> [<utt_id> ...]

Usage:
    python prepare_data.py --out data --max-utts 2000 --dev-utts 50
"""
from __future__ import annotations

import argparse
import os
from collections import defaultdict
from pathlib import Path

import soundfile as sf
from datasets import load_dataset
from tqdm import tqdm


def write_split(rows: list[tuple[str, str, str, str]], split_dir: Path) -> None:
    """rows: list of (utt_id, wav_path, text, spk_id)."""
    split_dir.mkdir(parents=True, exist_ok=True)
    spk2utt: dict[str, list[str]] = defaultdict(list)
    with (
        open(split_dir / "wav.scp", "w") as fw,
        open(split_dir / "text", "w") as ft,
        open(split_dir / "utt2spk", "w") as fu,
    ):
        for utt, wav, text, spk in rows:
            fw.write(f"{utt} {wav}\n")
            ft.write(f"{utt} {text}\n")
            fu.write(f"{utt} {spk}\n")
            spk2utt[spk].append(utt)
    with open(split_dir / "spk2utt", "w") as fs:
        for spk, utts in spk2utt.items():
            fs.write(f"{spk} {' '.join(utts)}\n")
    print(f"[prepare_data] {split_dir}: {len(rows)} utts, {len(spk2utt)} speakers")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=os.environ.get("DATASET_ID", "kresnik/zeroth_korean"))
    ap.add_argument("--out", default="data")
    ap.add_argument("--max-utts", type=int, default=int(os.environ.get("MAX_TRAIN_UTTS", "2000")))
    ap.add_argument("--dev-utts", type=int, default=50)
    ap.add_argument("--wav-dir", default="data/wavs")
    args = ap.parse_args()

    wav_dir = Path(args.wav_dir).resolve()
    wav_dir.mkdir(parents=True, exist_ok=True)

    # Stream so we never materialize the whole corpus on disk.
    ds = load_dataset(args.dataset, split="train", streaming=True)

    rows: list[tuple[str, str, str, str]] = []
    want = args.max_utts + args.dev_utts
    for i, ex in enumerate(tqdm(ds, total=want, desc="exporting")):
        if len(rows) >= want:
            break
        audio = ex["audio"]
        text = (ex.get("text") or "").strip()
        if not text:
            continue
        # Speaker id: Zeroth encodes it in the file id; fall back to a bucket.
        spk = str(ex.get("speaker_id") or ex.get("id", f"spk{i % 50}")).split("_")[0]
        utt = f"{spk}-{i:06d}"
        wav_path = wav_dir / f"{utt}.wav"
        sf.write(wav_path, audio["array"], audio["sampling_rate"])
        rows.append((utt, str(wav_path), text, spk))

    out = Path(args.out)
    write_split(rows[args.dev_utts:], out / "train")
    write_split(rows[: args.dev_utts], out / "dev")
    print(f"[prepare_data] done -> {out}/train, {out}/dev")


if __name__ == "__main__":
    main()
