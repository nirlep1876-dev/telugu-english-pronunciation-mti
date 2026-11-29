"""Stage 2 (laptop): record one speaker, one clip per word, in prompt order.

Usage:  python 2_record.py S01
For each word: press Enter, the speaker says the word once, the clip is saved
as data/audio/S01/S01_P01A_r1.wav. Re-run the same command to resume.
Needs: pip install sounddevice
"""
import os
import sys

import numpy as np
import sounddevice as sd

import config
from common import clip_name, prompt_order, write_wav


def record_clip():
    n = int(config.CLIP_SECONDS * config.SAMPLE_RATE)
    audio = sd.rec(n, samplerate=config.SAMPLE_RATE, channels=1, dtype="float32")
    sd.wait()
    return audio[:, 0]


def level_warning(audio):
    peak = float(np.max(np.abs(audio)))
    if peak < 0.05:
        return "TOO QUIET - move closer to the mic"
    if peak > 0.98:
        return "CLIPPED - move back a little"
    return ""


def main(spk):
    items = prompt_order(spk)
    out_dir = os.path.join(config.AUDIO_DIR, spk)
    todo = [it for it in items
            if not os.path.exists(os.path.join(out_dir, clip_name(spk, it[0], it[2])))]
    print(f"Speaker {spk}: {len(items) - len(todo)} done, {len(todo)} to record.")
    for k, (wid, word, rep) in enumerate(todo, 1):
        path = os.path.join(out_dir, clip_name(spk, wid, rep))
        while True:
            print("\n" + "=" * 40)
            print(f"  [{k}/{len(todo)}]      {word}")
            print("=" * 40)
            cmd = input("Enter = record, q = quit: ").strip().lower()
            if cmd == "q":
                print("Stopped. Run the same command again to resume.")
                return
            print("  Recording... speak now")
            audio = record_clip()
            warn = level_warning(audio)
            if warn:
                print("  ! " + warn)
            keep = input("Enter = keep, r = redo: ").strip().lower()
            if keep != "r":
                write_wav(path, audio)
                break
    print(f"\nAll {len(items)} clips recorded for {spk}.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python 2_record.py S01")
    main(sys.argv[1])
