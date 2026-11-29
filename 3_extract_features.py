"""Stage 3: measure acoustic cues in every clip.

Usage:  python 3_extract_features.py
Writes results/features.csv (one row per clip). Uses Praat through parselmouth
when installed (pip install praat-parselmouth); formant (F2) cues need it.
"""
import csv
import glob
import os

import config
import common
from common import FEATURES, HAVE_PRAAT, extract_features, load_words, parse_clip_name


def _patch_parselmouth_sound():
    """Allow dynamic attributes (like _formant_cache) on parselmouth.Sound objects."""
    if not HAVE_PRAAT:
        return
    try:
        import parselmouth

        if getattr(parselmouth.Sound, "_is_attr_safe", False):
            return

        _OrigSound = parselmouth.Sound

        class AttrSafeSound(_OrigSound):
            """Pure-Python subclass of parselmouth.Sound that supports __dict__ attributes."""
            _is_attr_safe = True

        parselmouth.Sound = AttrSafeSound
        if hasattr(common, "parselmouth"):
            common.parselmouth.Sound = AttrSafeSound
    except Exception:
        pass


def main():
    if not HAVE_PRAAT:
        print("NOTE: parselmouth not installed - using simple numpy measures, no formants. "
              "Install with: pip install praat-parselmouth")

    _patch_parselmouth_sound()

    words = {w["word_id"]: w for w in load_words()}
    clips = sorted(
        c for c in glob.glob(os.path.join(config.AUDIO_DIR, "*", "*.wav"))
        if parse_clip_name(c)
    )
    if not clips:
        raise SystemExit("No clips found - record first.")

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    out = os.path.join(config.RESULTS_DIR, "features.csv")
    errors = 0

    with open(out, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["file", "speaker", "word_id", "word", "contrast", "target", "rep"] + FEATURES
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for i, c in enumerate(clips, 1):
            info = parse_clip_name(c)
            wd = words[info["word_id"]]
            try:
                feats = extract_features(c)
            except Exception as e:
                errors += 1
                if errors <= 10:
                    print(f"  could not analyse {os.path.basename(c)}: {e}")
                feats = {}
            w.writerow({
                "file": os.path.basename(c),
                **info,
                "word": wd["word"],
                "contrast": wd["contrast"],
                "target": wd["target"],
                **{k: feats.get(k, "") for k in FEATURES},
            })
            if i % 100 == 0:
                print(f"  {i}/{len(clips)}")

    if errors > 10:
        print(f"  ... ({errors} total errors across {len(clips)} clips)")
    print(f"Measured {len(clips)} clips -> {out}")


if __name__ == "__main__":
    main()