"""Stage 1: make a printable prompt sheet for each speaker.

Usage:  python 1_make_prompts.py S01 S02 S03 ...
Creates prompts/S01_prompts.csv and prompts/S01_prompts.html (open in a
browser and print, or show on a second screen while recording).
"""
import csv
import html
import os
import sys

import config
from common import clip_name, prompt_order


def main(speakers):
    os.makedirs(config.PROMPT_DIR, exist_ok=True)
    for spk in speakers:
        items = prompt_order(spk)
        csv_path = os.path.join(config.PROMPT_DIR, f"{spk}_prompts.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["number", "word", "word_id", "rep", "file"])
            for i, (wid, word, rep) in enumerate(items, 1):
                w.writerow([i, word, wid, rep, clip_name(spk, wid, rep)])
        rows = "".join(
            f"<div class='c'><span>{i}</span>{html.escape(word)}</div>"
            for i, (_, word, _) in enumerate(items, 1))
        page = ("<!doctype html><meta charset='utf-8'><title>Prompts " + spk +
                "</title><style>body{font-family:sans-serif}"
                ".g{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}"
                ".c{border:1px solid #999;padding:14px;font-size:34px;text-align:center}"
                ".c span{display:block;font-size:12px;color:#666}</style>"
                f"<h2>Speaker {spk}: read each word once, pause 1 second between words</h2>"
                f"<div class='g'>{rows}</div>")
        with open(os.path.join(config.PROMPT_DIR, f"{spk}_prompts.html"), "w",
                  encoding="utf-8") as f:
            f.write(page)
        print(f"{spk}: {len(items)} prompts -> {csv_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python 1_make_prompts.py S01 S02 ...")
    main(sys.argv[1:])
