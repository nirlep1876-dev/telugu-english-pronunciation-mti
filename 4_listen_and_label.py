"""Stage 4: listen to each clip and record what sound you actually hear.

Usage:  python 4_listen_and_label.py L1        (L1 = your listener code; L2 for the second listener)
Clips are played in a random order without the speaker's details, so you are
not influenced by who is speaking. For each clip, type the number of what you
heard. Enter = play again, q = quit (re-run to continue).
Saves labels/labels_L1.csv.   Needs: pip install sounddevice
"""
import csv
import glob
import os
import random
import sys

import sounddevice as sd

import config
from common import load_words, parse_clip_name, read_audio


def main(listener):
    words = {w["word_id"]: w for w in load_words()}
    clips = sorted(c for c in glob.glob(os.path.join(config.AUDIO_DIR, "*", "*.wav")) if parse_clip_name(c))
    random.Random(listener).shuffle(clips)
    os.makedirs(config.LABEL_DIR, exist_ok=True)
    out = os.path.join(config.LABEL_DIR, f"labels_{listener}.csv")
    done = set()
    if os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            done = {r["file"] for r in csv.DictReader(f)}
    todo = [c for c in clips if os.path.basename(c) not in done]
    print(f"{len(done)} labelled, {len(todo)} to go.")
    new = not os.path.exists(out)
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["file", "word_id", "label"])
        for k, c in enumerate(todo, 1):
            wd = words[parse_clip_name(c)["word_id"]]
            opts = config.OPTIONS[wd["contrast"]]
            audio, sr = read_audio(c)
            print(f"\n[{k}/{len(todo)}]  word: {wd['word'].upper()}   (listen to: {wd['contrast']})")
            print("   " + "   ".join(f"{i + 1}={o}" for i, o in enumerate(opts)))
            while True:
                sd.play(audio, sr)
                sd.wait()
                ans = input("What did you hear? ").strip().lower()
                if ans == "q":
                    print("Saved. Run again to continue.")
                    return
                if ans.isdigit() and 1 <= int(ans) <= len(opts):
                    w.writerow([os.path.basename(c), wd["word_id"], opts[int(ans) - 1]])
                    f.flush()
                    break
    print("All clips labelled.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python 4_listen_and_label.py L1")
    main(sys.argv[1])
