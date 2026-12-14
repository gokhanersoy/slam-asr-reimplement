#!/usr/bin/env python3
"""
METU Turkish Microphone Speech v 1.0 (LDC) dataset preparation script for SLAM-ASR.

Extracts speech-text WAV/TXT pairs from data.zip (full 120-speaker archive) or an
already-extracted speech-text directory into local SSD, decodes METU-ASCII Turkish
characters (C->ç, G->ğ, I->ı, O->ö, S->ş, U->ü), optionally excludes known misaligned
LDC speakers (s1054, s1074), and creates reproducible speaker-disjoint 80/10/10
train/val/test JSONL manifests.
"""

import argparse
import json
import os
import random
import re
import shutil
import zipfile
from typing import Dict, List, Optional, Set, Tuple

import soundfile as sf


METU_CHAR_MAP = str.maketrans({
    "C": "ç",
    "G": "ğ",
    "I": "ı",
    "O": "ö",
    "S": "ş",
    "U": "ü",
})

DEFAULT_EXCLUDED_SPEAKERS = ("s1054", "s1074")


def decode_metu_turkish(raw_text: str) -> str:
    """Decode METU 1.0 ASCII uppercase Turkish encoding to standard UTF-8 Turkish."""
    text = raw_text.replace("\ufeff", "").strip()
    text = text.translate(METU_CHAR_MAP)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def find_speech_text_root(search_root: str) -> Optional[str]:
    """Locate the directory directly containing sXXXX speaker folders."""
    if not search_root or not os.path.exists(search_root):
        return None
    if any(
        re.match(r"^s\d{4}$", d) and os.path.isdir(os.path.join(search_root, d))
        for d in os.listdir(search_root)
    ):
        return search_root
    for root, dirs, _ in os.walk(search_root):
        if any(re.match(r"^s\d{4}$", d) for d in dirs):
            return root
    return None


def extract_or_copy_metu(
    zip_path: Optional[str],
    speech_text_dir: Optional[str],
    cache_dir: str,
) -> Tuple[str, str]:
    """Prepare METU audio/transcript files on local SSD and return (speech_root, source_tag)."""
    use_zip = bool(zip_path and os.path.exists(zip_path))
    source_tag = "full_zip" if use_zip else "drive_folder"
    marker_path = os.path.join(os.path.dirname(cache_dir), f".ready_{source_tag}")

    if os.path.exists(marker_path):
        cached_root = find_speech_text_root(cache_dir)
        if cached_root:
            print(f"[*] Yerel METU SSD önbelleği zaten hazır ({source_tag}): {cached_root}")
            return cached_root, source_tag

    if os.path.exists(cache_dir):
        shutil.rmtree(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)

    if use_zip:
        print(f"[*] Tam METU 1.0 arşivi (data.zip) yerel SSD'ye açılıyor: {zip_path}")
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = [
                m for m in zf.namelist()
                if "speech-text/" in m.replace("\\", "/")
                and not m.endswith("/")
                and (m.lower().endswith(".wav") or m.lower().endswith(".txt"))
            ]
            if not members:
                raise RuntimeError("data.zip içinde 'speech-text/' altında .wav/.txt dosyası bulunamadı!")
            print(f"[*] Arşivden {len(members)} dosya (speech-text .wav/.txt) çıkartılıyor...")
            for m in members:
                zf.extract(m, cache_dir)
        local_root = find_speech_text_root(cache_dir)
    else:
        if not speech_text_dir or not os.path.exists(speech_text_dir):
            raise FileNotFoundError(
                f"METU veri seti bulunamadı!\n"
                f"  - Aranan zip    : {zip_path}\n"
                f"  - Aranan klasör : {speech_text_dir}"
            )
        print(f"[*] METU speech-text klasörü yerel SSD'ye kopyalanıyor: {speech_text_dir}")
        shutil.copytree(speech_text_dir, os.path.join(cache_dir, "speech-text"))
        local_root = find_speech_text_root(cache_dir)

    if not local_root:
        raise RuntimeError(f"Yerel METU konuşmacı dizinleri (sXXXX) bulunamadı: {cache_dir}")

    with open(marker_path, "w", encoding="utf-8") as mf:
        mf.write(local_root)
    return local_root, source_tag


def split_speakers(
    speakers: List[str],
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> Tuple[List[str], List[str], List[str]]:
    """Deterministic speaker-disjoint split into train / val / test lists."""
    if not (0.0 < train_ratio < 1.0 and 0.0 < val_ratio < 1.0 and train_ratio + val_ratio < 1.0):
        raise ValueError("train_ratio and val_ratio must be in (0, 1) and sum to < 1.")
    shuffled = sorted(speakers)
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    n = len(shuffled)
    if n < 3:
        raise ValueError(f"Need at least 3 speakers for train/val/test split, got {n}.")
    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1, int(round(n * val_ratio)))
    if n_train + n_val >= n:
        n_val = max(1, n - n_train - 1)
    train_spks = sorted(shuffled[:n_train])
    val_spks = sorted(shuffled[n_train:n_train + n_val])
    test_spks = sorted(shuffled[n_train + n_val:])
    return train_spks, val_spks, test_spks


def prepare_metu_manifests(
    speech_root: str,
    output_dir: str,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    seed: int = 42,
    exclude_speakers: Optional[Set[str]] = None,
    min_duration: float = 0.3,
    max_duration: float = 30.0,
) -> Dict[str, object]:
    """Scan speaker folders, decode transcripts, and write train/val/test JSONL manifests."""
    os.makedirs(output_dir, exist_ok=True)
    exclude_set = set(exclude_speakers or ())

    all_speakers = sorted(
        d for d in os.listdir(speech_root)
        if re.match(r"^s\d{4}$", d) and os.path.isdir(os.path.join(speech_root, d))
    )
    excluded_found = sorted(s for s in all_speakers if s in exclude_set)
    active_speakers = [s for s in all_speakers if s not in exclude_set]

    train_spks, val_spks, test_spks = split_speakers(
        active_speakers, train_ratio=train_ratio, val_ratio=val_ratio, seed=seed
    )
    spk_to_split = {}
    for s in train_spks:
        spk_to_split[s] = "train"
    for s in val_spks:
        spk_to_split[s] = "val"
    for s in test_spks:
        spk_to_split[s] = "test"

    splits: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    durations: Dict[str, float] = {"train": 0.0, "val": 0.0, "test": 0.0}
    sample_conversions = []
    skipped = 0

    for spk in active_speakers:
        split_name = spk_to_split[spk]
        spk_dir = os.path.join(speech_root, spk)
        wav_files = sorted(f for f in os.listdir(spk_dir) if f.lower().endswith(".wav"))
        for wav_name in wav_files:
            stem = os.path.splitext(wav_name)[0]
            wav_path = os.path.abspath(os.path.join(spk_dir, wav_name))
            txt_path = os.path.join(spk_dir, stem + ".txt")
            if not os.path.exists(txt_path) or os.path.getsize(wav_path) <= 44:
                skipped += 1
                continue
            with open(txt_path, "r", encoding="utf-8", errors="replace") as tf:
                raw_text = tf.read().strip()
            decoded = decode_metu_turkish(raw_text)
            if not decoded:
                skipped += 1
                continue
            try:
                dur = float(sf.info(wav_path).duration)
            except Exception:
                skipped += 1
                continue
            if dur < min_duration or dur > max_duration:
                skipped += 1
                continue

            key = f"metu_{split_name}_{stem.replace('-', '_')}"
            splits[split_name].append({
                "key": key,
                "audio_filepath": wav_path,
                "text": decoded,
                "duration": round(dur, 4),
                "speaker": spk,
            })
            durations[split_name] += dur
            if len(sample_conversions) < 4:
                sample_conversions.append((key, raw_text, decoded, dur))

    for split_name, entries in splits.items():
        manifest_path = os.path.join(output_dir, f"{split_name}.jsonl")
        with open(manifest_path, "w", encoding="utf-8") as mf:
            for item in entries:
                mf.write(json.dumps(item, ensure_ascii=False) + "\n")

    summary = {
        "seed": seed,
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "excluded_speakers": excluded_found,
        "num_speakers": {
            "total_found": len(all_speakers),
            "active": len(active_speakers),
            "train": len(train_spks),
            "val": len(val_spks),
            "test": len(test_spks),
        },
        "num_utterances": {k: len(v) for k, v in splits.items()},
        "duration_hours": {k: round(v / 3600.0, 3) for k, v in durations.items()},
        "skipped_files": skipped,
        "speakers": {
            "train": train_spks,
            "val": val_spks,
            "test": test_spks,
        },
    }
    summary_path = os.path.join(output_dir, "split_summary.json")
    with open(summary_path, "w", encoding="utf-8") as sf_out:
        json.dump(summary, sf_out, ensure_ascii=False, indent=2)

    print("\n" + "=" * 72)
    print("[*] METU TURKISH MICROPHONE SPEECH v 1.0 (SPEAKER-DISJOINT) ÖZETİ")
    print("=" * 72)
    print(f"  • Bulunan / Aktif Konuşmacı : {len(all_speakers)} / {len(active_speakers)} (Hariç: {excluded_found or 'Yok'})")
    for split_name in ("train", "val", "test"):
        n_spk = summary["num_speakers"][split_name]
        n_utt = summary["num_utterances"][split_name]
        hrs = summary["duration_hours"][split_name]
        mpath = os.path.abspath(os.path.join(output_dir, f"{split_name}.jsonl"))
        print(f"  [{split_name.upper():5s}] {n_spk:3d} konuşmacı | {n_utt:5,d} kayıt | {hrs:5.2f} saat -> {mpath}")
    print(f"  • Atlanan kayıt             : {skipped}")
    print(f"  • Bölüt özeti               : {os.path.abspath(summary_path)}")
    print("-" * 72)
    print("[*] Örnek METU-ASCII -> UTF-8 Dönüşümleri:")
    for k, raw, dec, dur in sample_conversions:
        print(f"  [{k} | {dur:.2f}s]")
        print(f"    RAW : {raw}")
        print(f"    UTF8: {dec}")
    print("=" * 72 + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Prepare speaker-disjoint METU 1.0 manifests for SLAM-ASR.")
    parser.add_argument(
        "--zip_path",
        type=str,
        default="/content/drive/MyDrive/_Akademik_/Doktora (Gazi)/datasets/speech/LDC/METU Turkish Microphone Speech v 1.0/data.zip",
        help="Path to METU 1.0 data.zip archive.",
    )
    parser.add_argument(
        "--speech_text_dir",
        type=str,
        default="/content/drive/MyDrive/_Akademik_/Doktora (Gazi)/datasets/speech/LDC/METU Turkish Microphone Speech v 1.0/data/speech-text",
        help="Fallback path to extracted speech-text folder if data.zip is unavailable.",
    )
    parser.add_argument("--output_dir", type=str, default="data/metu", help="Output directory for manifests and cache.")
    parser.add_argument("--train_ratio", type=float, default=0.80, help="Speaker ratio for train split.")
    parser.add_argument("--val_ratio", type=float, default=0.10, help="Speaker ratio for validation split.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for speaker-disjoint split.")
    parser.add_argument(
        "--exclude_speakers",
        type=str,
        default=",".join(DEFAULT_EXCLUDED_SPEAKERS),
        help="Comma-separated speaker IDs to exclude (default: s1054,s1074 with misaligned LDC transcripts). Pass empty string to include all.",
    )
    parser.add_argument("--min_duration", type=float, default=0.3, help="Minimum utterance duration in seconds.")
    parser.add_argument("--max_duration", type=float, default=30.0, help="Maximum utterance duration in seconds.")
    args = parser.parse_args()

    exclude_set = {s.strip() for s in args.exclude_speakers.split(",") if s.strip()}
    cache_dir = os.path.join(args.output_dir, "speech_text_cache")
    speech_root, _ = extract_or_copy_metu(args.zip_path, args.speech_text_dir, cache_dir)
    prepare_metu_manifests(
        speech_root=speech_root,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
        exclude_speakers=exclude_set,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
    )


if __name__ == "__main__":
    main()
