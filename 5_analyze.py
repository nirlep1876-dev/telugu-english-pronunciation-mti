"""Stage 5: which substitutions occur, how often, for whom, and what the acoustics show.

Usage:  python 5_analyze.py
Reads results/labels_final.csv, results/features.csv and speakers.csv.
Learner results exclude reference speakers (is_reference = yes).
Outputs in results/:
  table1_realisations.csv     % of each realisation for each target sound   <- main table
  table2_words.csv            % target-like per word
  table3_by_group.csv         % target-like by age of starting English and by schooling medium
  table4_cues.csv             mean acoustic cues per realisation
  stats.txt                   chi-square tests (age band vs target-like)
  fig1_realisations.png, fig2_age_of_learning.png, fig3_cues.png, summary.md
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import chi2_contingency

import config
from common import load_words

R = config.RESULTS_DIR
KEY_CUE = {"v_w": ("onset_hf_ratio", "high-frequency energy at onset (friction)"),
           "z_dz": ("onset_rise_db_per_ms", "onset abruptness, dB/ms (burst vs. hiss)"),
           "f_p": ("onset_rise_db_per_ms", "onset abruptness, dB/ms (burst vs. hiss)"),
           "th": ("onset_rise_db_per_ms", "onset abruptness, dB/ms (stop vs. friction)"),
           "final_cluster": ("voiced_frac_last_80ms", "voicing in last 80 ms (added vowel)"),
           "s_cluster": ("voiced_frac_first_80ms", "voicing in first 80 ms (vowel before s)")}


def band(age):
    try:
        a = float(age)
    except (TypeError, ValueError):
        return "unknown"
    for lo, hi, name in config.AGE_BANDS:
        if lo <= a <= hi:
            return name
    return "unknown"


def load_speakers(path):
    raw_lines = [ln for ln in open(path, encoding="utf-8", errors="replace").read().splitlines() if ln.strip()]
    delim = ";" if raw_lines and raw_lines[0].count(";") > raw_lines[0].count(",") else ","
    rows = list(csv.reader(raw_lines, delimiter=delim))
    header_idx = 0
    for i, r in enumerate(rows):
        norm = [c.strip().lstrip("\ufeff").lower() for c in r]
        if any(k in norm for k in ("speaker_id", "speaker", "id", "code")):
            header_idx = i
            break
    header = [c.strip().lstrip("\ufeff").lower() for c in rows[header_idx]]
    data = []
    for r in rows[header_idx + 1:]:
        if not r or not any(c.strip() for c in r):
            continue
        padded = (r + [""] * len(header))[:len(header)]
        data.append([c.strip() for c in padded])
    spk = pd.DataFrame(data, columns=header)
    for alt in ("speaker", "id", "code"):
        if "speaker_id" not in spk.columns and alt in spk.columns:
            spk = spk.rename(columns={alt: "speaker_id"})
            break
    if "speaker_id" not in spk.columns and len(spk.columns) > 0:
        spk = spk.rename(columns={spk.columns[0]: "speaker_id"})
    spk = spk[spk["speaker_id"].str.match(r"^S\d+$", case=False, na=False)].copy()
    spk["speaker_id"] = spk["speaker_id"].str.upper()
    for col, default in [("english_start_age", ""), ("schooling_medium", "unknown"),
                         ("mother_tongue", "Telugu"), ("is_reference", "no")]:
        if col not in spk.columns:
            spk[col] = default
    return spk


def main():
    lab = pd.read_csv(os.path.join(R, "labels_final.csv"), encoding="utf-8")
    feat = pd.read_csv(os.path.join(R, "features.csv"), encoding="utf-8")
    words = pd.DataFrame(load_words())
    spk = load_speakers(config.SPEAKERS)

    d = lab.merge(feat.drop(columns=["word_id"]), on="file", how="left")
    d["speaker"] = d["speaker"].astype(str).str.strip().str.upper()
    d = d.merge(spk, left_on="speaker", right_on="speaker_id", how="left")
    d["target_like"] = (d["label"] == d["target"]).astype(int)
    d["age_band"] = d["english_start_age"].map(band)
    for col, default in [("schooling_medium", "unknown"), ("mother_tongue", "Telugu"), ("is_reference", "no")]:
        d[col] = d[col].replace("", default).fillna(default)

    learners = d[d["is_reference"].str.lower() != "yes"]
    print(f"{len(d)} labelled clips; {learners['speaker'].nunique()} learner speakers, "
          f"{d['speaker'].nunique() - learners['speaker'].nunique()} reference speakers.")

    # table 1: realisations of each target sound
    t1 = (learners.groupby(["contrast", "target"])["label"].value_counts(normalize=True)
          .mul(100).round(1).rename("percent").reset_index())
    t1["n"] = t1.groupby(["contrast", "target"])["percent"].transform("size")
    counts = learners.groupby(["contrast", "target"]).size().rename("clips").reset_index()
    t1 = t1.drop(columns="n").merge(counts, on=["contrast", "target"])
    t1.to_csv(os.path.join(R, "table1_realisations.csv"), index=False, encoding="utf-8")

    t2 = (learners.groupby(["word", "contrast", "target"])["target_like"].mean().mul(100).round(1)
          .rename("%_target_like").reset_index().sort_values("%_target_like"))
    t2.to_csv(os.path.join(R, "table2_words.csv"), index=False, encoding="utf-8")

    rows = []
    for col in ["age_band", "schooling_medium", "mother_tongue"]:
        g = learners.groupby([col, "contrast"])["target_like"].agg(["mean", "size"]).reset_index()
        for _, r in g.iterrows():
            rows.append({"grouping": col, "group": r[col], "contrast": r["contrast"],
                         "%_target_like": round(100 * r["mean"], 1), "clips": r["size"]})
    pd.DataFrame(rows).to_csv(os.path.join(R, "table3_by_group.csv"), index=False, encoding="utf-8")

    cues = [c for c, _ in KEY_CUE.values()] + ["noise_before_voicing_ms", "onset_centroid_hz", "f2_onset_hz", "voiced_runs"]
    cues = [c for c in dict.fromkeys(cues) if c in d]
    d.groupby(["contrast", "label"])[cues].mean().round(2).to_csv(os.path.join(R, "table4_cues.csv"), encoding="utf-8")

    # statistics: does age of starting English relate to target-like production?
    lines = ["Chi-square: target-like vs. age band of starting English (learners only)", ""]
    for c in sorted(learners["contrast"].unique()):
        sub = learners[(learners["contrast"] == c) & (learners["age_band"] != "unknown")]
        tab = pd.crosstab(sub["age_band"], sub["target_like"])
        if tab.shape[0] >= 2 and tab.shape[1] == 2:
            chi2, p, dof, _ = chi2_contingency(tab)
            lines.append(f"{c:<14} chi2 = {chi2:6.2f}, df = {dof}, p = {p:.4f}  (n = {len(sub)})")
        else:
            lines.append(f"{c:<14} not enough variation to test")
    lines += ["", "Clips from one speaker are not independent; treat p-values as a guide."]
    with open(os.path.join(R, "stats.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    # fig 1: stacked realisations for each main (non-control) target
    main_targets = words[words["note"] != "control"][["contrast", "target"]].drop_duplicates()
    bars = []
    for _, r in main_targets.iterrows():
        sub = t1[(t1["contrast"] == r["contrast"]) & (t1["target"] == r["target"])]
        if len(sub):
            lab_ = r["target"] if r["target"] != "kept" else ("final\nclusters" if r["contrast"] == "final_cluster" else "s +\nconsonant")
            bars.append((f"/{lab_}/" if r["target"] != "kept" else lab_, r["target"], sub))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    real_colors = {}
    for i, (name, tgt, sub) in enumerate(bars):
        bottom = 0
        sub = sub.assign(is_t=sub["label"] == tgt).sort_values(["is_t", "percent"], ascending=[False, False])
        for _, r in sub.iterrows():
            key = "as target" if r["label"] == tgt else r["label"]
            if key not in real_colors:
                real_colors[key] = "#9aa5b1" if key == "as target" else colors[(len(real_colors)) % 10]
            ax.bar(i, r["percent"], bottom=bottom, color=real_colors[key],
                   label=key if key not in ax.get_legend_handles_labels()[1] else None)
            if r["percent"] >= 8:
                ax.text(i, bottom + r["percent"] / 2, f"{r['percent']:.0f}%", ha="center", va="center", fontsize=8, color="white")
            bottom += r["percent"]
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([b[0] for b in bars])
    ax.set_ylabel("% of learner clips")
    ax.set_title("How each English target sound was produced (grey = as in the reference)")
    ax.legend(frameon=False, bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(R, "fig1_realisations.png"), dpi=200)
    plt.close(fig)

    # fig 2: target-like by age of starting English
    order = [n for _, _, n in config.AGE_BANDS]
    g = learners[learners["age_band"].isin(order)].groupby(["contrast", "age_band"])["target_like"].mean().mul(100)
    contrasts = sorted(learners["contrast"].unique())
    fig, ax = plt.subplots(figsize=(9, 4.5))
    w = 0.8 / len(order)
    for j, b in enumerate(order):
        vals = [g.get((c, b), float("nan")) for c in contrasts]
        ax.bar([k + (j - (len(order) - 1) / 2) * w for k in range(len(contrasts))], vals, w,
               label=f"started English {b}", color=colors[j])
    ax.set_xticks(range(len(contrasts)))
    ax.set_xticklabels([c.replace("_", " ") for c in contrasts])
    ax.set_ylabel("% target-like")
    ax.set_title("Target-like production by age of starting English (critical period?)")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(R, "fig2_age_of_learning.png"), dpi=200)
    plt.close(fig)

    # fig 3: key acoustic cue per realisation, one panel per contrast
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, (c, (cue, desc)) in zip(axes.flat, KEY_CUE.items()):
        sub = d[(d["contrast"] == c) & d[cue].notna()]
        labs = [l for l, n in sub["label"].value_counts().items() if n >= 3]
        if not labs:
            ax.set_axis_off()
            continue
        ax.boxplot([sub[sub["label"] == l][cue] for l in labs])
        ax.set_xticks(range(1, len(labs) + 1))
        ax.set_xticklabels(labs, fontsize=9)
        ax.set_title(c.replace("_", " "), fontsize=11)
        ax.set_ylabel(desc, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Do the acoustic cues separate what listeners heard?")
    fig.tight_layout()
    fig.savefig(os.path.join(R, "fig3_cues.png"), dpi=200)
    plt.close(fig)

    md = ["# Project D - summary", ""]
    for name, tgt, sub in bars:
        tl = sub.loc[sub["label"] == tgt, "percent"].sum()
        others = ", ".join(f"{r['label']} {r['percent']}%" for _, r in sub.iterrows() if r["label"] != tgt)
        md.append(f"- {name}: {tl:.1f}% as in reference; {others or 'no substitutions'}")
    md += ["", *lines]
    with open(os.path.join(R, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n".join(md))
    print(f"\nTables, charts and stats written to {R}/")


if __name__ == "__main__":
    main()