"""Stage 2 (phone fallback): split one long phone recording into clips.

The speaker reads the prompt sheet (prompts/S01_prompts.html) in order,
pausing about 1 second between words, into a phone voice recorder.
Usage:
  python 2b_split_phone_recording.py data/audio/Speaker_S04.m4a
  python 2b_split_phone_recording.py S04 data/audio/Speaker_S04.m4a
"""
import argparse
import glob
import os
import re
import sys

import numpy as np

import config
from common import clip_name, prompt_order, read_audio, write_wav


def infer_speaker_id(filename):
    base = os.path.splitext(os.path.basename(filename))[0]
    match = re.search(r"(S\d{2,})", base, re.IGNORECASE)
    return match.group(1).upper() if match else None


def compute_db(audio, sr, frame_step=0.005):
    hop = int(frame_step * sr)
    frames = len(audio) // hop
    rms = np.array([
        np.sqrt(np.mean(audio[i * hop:(i + 1) * hop] ** 2) + 1e-12)
        for i in range(frames)
    ])
    db = 20 * np.log10(rms / (rms.max() + 1e-12))
    return db, hop, frames


def find_segments_from_db(db, hop, frames, audio, sr, threshold_db,
                          min_silence, min_word=0.20, pad=0.1, frame_step=0.005,
                          min_peak_ratio=0.03):
    voiced = db > threshold_db
    segs, start, silent = [], None, 0
    gap = max(1, int(round(min_silence / frame_step)))
    global_peak = float(np.max(np.abs(audio))) + 1e-12

    for i, v in enumerate(voiced):
        if v:
            if start is None:
                start = i
            silent = 0
        elif start is not None:
            silent += 1
            if silent >= gap:
                end = i - silent + 1
                if (end - start) * frame_step >= min_word:
                    segs.append((start, end))
                start, silent = None, 0
    if start is not None and (frames - start) * frame_step >= min_word:
        segs.append((start, frames))

    p = int(pad * sr)
    clean_segs = []
    for s, e in segs:
        raw_slice = audio[s * hop:e * hop]
        if len(raw_slice) == 0:
            continue
        if float(np.max(np.abs(raw_slice))) < global_peak * min_peak_ratio:
            continue
        cs = max(0, s * hop - p)
        ce = min(len(audio), e * hop + p)
        if ce > cs:
            clean_segs.append((cs, ce))
    return clean_segs


def find_segments(audio, sr, threshold_db, min_silence, min_word=0.20, pad=0.1):
    db, hop, frames = compute_db(audio, sr, frame_step=0.005)
    return find_segments_from_db(
        db, hop, frames, audio, sr, threshold_db, min_silence, min_word, pad
    )


def auto_tune_segments(audio, sr, target_count, base_threshold, base_silence, base_min_word):
    db, hop, frames = compute_db(audio, sr, frame_step=0.005)

    segs = find_segments_from_db(
        db, hop, frames, audio, sr, base_threshold, base_silence, base_min_word
    )
    if len(segs) == target_count:
        return segs, (base_threshold, base_silence, base_min_word)

    thresholds = sorted(
        set([base_threshold] + list(np.arange(-44.0, -13.0, 1.0))),
        key=lambda x: abs(x - base_threshold)
    )
    silences = sorted(
        set([base_silence] + list(np.round(np.arange(0.07, 0.85, 0.005), 3))),
        key=lambda x: abs(x - base_silence)
    )
    min_words = sorted(
        set([base_min_word] + list(np.round(np.arange(0.14, 0.32, 0.02), 2))),
        key=lambda x: abs(x - base_min_word)
    )

    best_exact = None
    best_score = float("inf")
    closest_segs = segs
    closest_params = (base_threshold, base_silence, base_min_word)

    for mw in min_words:
        for th in thresholds:
            for sil in silences:
                cand = find_segments_from_db(
                    db, hop, frames, audio, sr, th, sil, mw
                )
                diff = abs(len(cand) - target_count)
                if diff < abs(len(closest_segs) - target_count):
                    closest_segs = cand
                    closest_params = (th, sil, mw)

                if len(cand) == target_count:
                    durations = [(e - s) / sr for s, e in cand]
                    short_penalty = sum(1 for d in durations if d < 0.22) * 5.0
                    score = (
                        abs(th - base_threshold) * 0.5
                        + abs(sil - base_silence) * 10.0
                        + abs(mw - base_min_word) * 10.0
                        + short_penalty
                    )
                    if score < best_score:
                        best_score = score
                        best_exact = (cand, (th, sil, mw))

    if best_exact is not None:
        return best_exact
    return closest_segs, closest_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("args", nargs="+",
                    help="Either <recording_path> or <speaker_id> <recording_path>")
    ap.add_argument("--threshold", type=float, default=-32,
                    help="dB below the loudest frame counted as silence (default -32)")
    ap.add_argument("--min-silence", type=float, default=0.4,
                    help="seconds of silence that separate two words (default 0.4)")
    ap.add_argument("--min-word", type=float, default=0.20,
                    help="minimum word duration in seconds (default 0.20)")
    ap.add_argument("--no-auto", action="store_true",
                    help="disable automatic parameter search")
    a = ap.parse_args()

    if len(a.args) == 1:
        recording = a.args[0]
        speaker = infer_speaker_id(recording)
        if not speaker:
            print(f"Error: Could not detect speaker ID (like S01) from '{recording}'.")
            sys.exit(1)
    elif len(a.args) == 2:
        speaker, recording = a.args[0].upper(), a.args[1]
        if speaker == "AUTO":
            speaker = infer_speaker_id(recording)
        else:
            inferred = infer_speaker_id(recording)
            if inferred and inferred != speaker:
                print(f"ERROR: Speaker ID '{speaker}' does not match filename '{recording}' ({inferred}).")
                sys.exit(1)
    else:
        ap.error("Expected <recording> or <speaker> <recording>")

    audio, sr = read_audio(recording)
    items = prompt_order(speaker)

    if a.no_auto:
        segs = find_segments(audio, sr, a.threshold, a.min_silence, a.min_word)
        used = (a.threshold, a.min_silence, a.min_word)
    else:
        segs, used = auto_tune_segments(
            audio, sr, len(items), a.threshold, a.min_silence, a.min_word
        )

    print(
        f"[{speaker}] Detected {len(segs)} words; prompt sheet has {len(items)} "
        f"(threshold={used[0]:.1f} dB, min_silence={used[1]:.3f} s, min_word={used[2]:.2f} s)."
    )

    if len(segs) != len(items):
        if len(segs) < len(items):
            print("Too few words found (words merged). Check your edited pauses or try --threshold -35.")
        else:
            print("Too many words found (noise/breaths counted). Try --threshold -28 or --min-word 0.24.")
        print("Nothing saved.")
        return

    out_dir = os.path.join(config.AUDIO_DIR, speaker)
    os.makedirs(out_dir, exist_ok=True)
    for old_wav in glob.glob(os.path.join(out_dir, "*.wav")):
        os.remove(old_wav)

    for (s, e), (wid, _, rep) in zip(segs, items):
        write_wav(os.path.join(out_dir, clip_name(speaker, wid, rep)), audio[s:e], sr)
    print(f"[{speaker}] Saved {len(segs)} non-empty clips to {out_dir}.")


if __name__ == "__main__":
    main()