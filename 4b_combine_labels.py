"""Stage 4b: compare two listeners and make the final labels.

Usage:  python 4b_combine_labels.py
Reads labels/labels_*.csv. Where listeners agree, that is the final label.
Disagreements go to results/disagreements.csv: listen together, write the
agreed answer in the 'resolved' column, save, and run this script again.
Writes results/labels_final.csv and results/agreement.txt (with Cohen's kappa).
"""
import csv
import glob
import os
from collections import Counter, defaultdict

import config
from common import load_words


def kappa(pairs):
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main():
    words = {w["word_id"]: w for w in load_words()}
    files = sorted(glob.glob(os.path.join(config.LABEL_DIR, "labels_*.csv")))
    if not files:
        raise SystemExit("No label files in labels/ - run 4_listen_and_label.py first.")
    by_clip = defaultdict(dict)
    for p in files:
        lis = os.path.basename(p)[7:-4]
        with open(p, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                by_clip[r["file"]][lis] = (r["word_id"], r["label"])
    dis_path = os.path.join(config.RESULTS_DIR, "disagreements.csv")
    resolved = {}
    if os.path.exists(dis_path):
        with open(dis_path, encoding="utf-8") as f:
            resolved = {r["file"]: r["resolved"].strip() for r in csv.DictReader(f) if r["resolved"].strip()}

    final, disagreements, pairs_by_contrast = [], [], defaultdict(list)
    for clip, labs in sorted(by_clip.items()):
        wid = next(iter(labs.values()))[0]
        contrast = words[wid]["contrast"]
        vals = [v[1] for v in labs.values()]
        if len(vals) >= 2:
            pairs_by_contrast[contrast].append((vals[0], vals[1]))
        if len(set(vals)) == 1:
            final.append((clip, wid, vals[0], "agreed" if len(vals) > 1 else "one listener"))
        else:
            # keep every disagreement in the file, with its resolution if one was written
            disagreements.append({"file": clip, "word": words[wid]["word"], "contrast": contrast,
                                  **{f"listener_{k}": v[1] for k, v in labs.items()},
                                  "resolved": resolved.get(clip, "")})
            if clip in resolved:
                final.append((clip, wid, resolved[clip], "resolved"))
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(config.RESULTS_DIR, "labels_final.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "word_id", "label", "how"])
        w.writerows(final)
    if disagreements:
        keys = sorted({k for d in disagreements for k in d}, key=lambda k: (k != "file", k != "word", k != "contrast", k == "resolved", k))
        with open(dis_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(disagreements)
    lines = ["Listener agreement (clips heard by two listeners)", ""]
    allp = [p for v in pairs_by_contrast.values() for p in v]
    for c, prs in sorted(pairs_by_contrast.items()):
        lines.append(f"{c:<14} n={len(prs):<5} agreement {100 * sum(a == b for a, b in prs) / len(prs):5.1f}%   kappa {kappa(prs):.2f}")
    if allp:
        lines.append(f"{'ALL':<14} n={len(allp):<5} agreement {100 * sum(a == b for a, b in allp) / len(allp):5.1f}%   kappa {kappa(allp):.2f}")
    open_ = sum(1 for d in disagreements if not d["resolved"])
    lines += ["", f"Final labels: {len(final)}   still to resolve: {open_}"]
    with open(os.path.join(config.RESULTS_DIR, "agreement.txt"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    if open_:
        print(f"Resolve the clips in {dis_path} (fill 'resolved'), then run this again.")


if __name__ == "__main__":
    main()
