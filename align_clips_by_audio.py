"""Automatically align split .wav clips to their true spoken word_id using Whisper.

Usage: python align_clips_by_audio.py
"""
from difflib import SequenceMatcher
import glob
import os
import re
import shutil

from faster_whisper import WhisperModel
import numpy as np
from scipy.optimize import linear_sum_assignment

import config
from common import clip_name, load_words, parse_clip_name, read_audio


def phonetic_norm(text):
    """Normalize common Telugu/Indian-English consonant substitutions for matching."""
    t = re.sub(r"[^a-z]", "", text.lower())
    t = t.replace("th", "t").replace("dh", "d").replace("ph", "f")
    t = t.replace("v", "w").replace("f", "p").replace("z", "j")
    return t


def word_similarity(spoken, target):
    s_clean = re.sub(r"[^a-z]", "", spoken.lower())
    t_clean = re.sub(r"[^a-z]", "", target.lower())
    if not s_clean:
        return 0.0
    if s_clean == t_clean:
        return 1.0
    raw_sim = SequenceMatcher(None, s_clean, t_clean).ratio()
    phon_sim = SequenceMatcher(None, phonetic_norm(s_clean), phonetic_norm(t_clean)).ratio()
    return 0.6 * raw_sim + 0.4 * phon_sim


def load_16k_mono(wpath):
    """Load audio via common.read_audio (ffmpeg) and resample to 16 kHz float32 for Whisper."""
    audio, sr = read_audio(wpath)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if sr != 16000 and len(audio) > 0:
        new_len = int(round(len(audio) * 16000.0 / sr))
        old_idx = np.linspace(0, len(audio) - 1, num=len(audio))
        new_idx = np.linspace(0, len(audio) - 1, num=new_len)
        audio = np.interp(new_idx, old_idx, audio).astype(np.float32)
    return audio


def main():
    words = load_words()  # 36 words
    print("Loading local Whisper model (base.en)...")
    model = WhisperModel("base.en", device="cpu", compute_type="int8")

    # Build 108 target slots: 36 words x 3 reps
    slots = []
    for wd in words:
        for rep in (1, 2, 3):
            slots.append((wd["word_id"], wd["word"], rep))

    speaker_dirs = sorted(
        d for d in glob.glob(os.path.join(config.AUDIO_DIR, "S*"))
        if os.path.isdir(d)
    )

    for spk_dir in speaker_dirs:
        spk = os.path.basename(spk_dir)
        wavs = sorted(c for c in glob.glob(os.path.join(spk_dir, "*.wav")) if parse_clip_name(c))
        if len(wavs) != len(slots):
            print(f"[{spk}] Skipping: found {len(wavs)} clips, expected {len(slots)}.")
            continue

        print(f"\n[{spk}] Transcribing {len(wavs)} clips...")
        spoken_texts = []
        prompt_str = ", ".join(w["word"] for w in words)
        for wpath in wavs:
            audio_16k = load_16k_mono(wpath)
            segments, _ = model.transcribe(
                audio_16k,
                language="en",
                beam_size=3,
                vad_filter=False,
                initial_prompt=prompt_str,
            )
            txt = " ".join(seg.text.strip() for seg in segments).strip()
            spoken_texts.append(txt)

        # Build score matrix [num_clips x 108 slots]
        n = len(wavs)
        cost = np.zeros((n, n), dtype=float)
        for i, spoken in enumerate(spoken_texts):
            for j, (_, target_word, _) in enumerate(slots):
                sim = word_similarity(spoken, target_word)
                cost[i, j] = 1.0 - sim

        row_ind, col_ind = linear_sum_assignment(cost)

        tmp_dir = os.path.join(spk_dir, "_tmp_aligned")
        os.makedirs(tmp_dir, exist_ok=True)

        low_conf = 0
        for r, c in zip(row_ind, col_ind):
            wid, target_word, rep = slots[c]
            sim = 1.0 - cost[r, c]
            if sim < 0.65:
                low_conf += 1
            new_path = os.path.join(tmp_dir, clip_name(spk, wid, rep))
            shutil.move(wavs[r], new_path)

        for f in glob.glob(os.path.join(tmp_dir, "*.wav")):
            shutil.move(f, os.path.join(spk_dir, os.path.basename(f)))
        os.rmdir(tmp_dir)

        print(f"[{spk}] Aligned and renamed all {n} clips ({low_conf} low-confidence matches).")

    print("\nAll speakers aligned! Now re-run: python 3_extract_features.py")


if __name__ == "__main__":
    main()