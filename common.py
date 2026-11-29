"""Shared helpers: word list, file names, audio I/O, acoustic features."""
import csv
import os
import random
import re
import subprocess

import numpy as np
from scipy.io import wavfile
from scipy.signal import find_peaks

import config

FILENAME_RE = re.compile(r"^(S\d+)_(D\d+)_r(\d+)\.wav$")


def load_words():
    with open(config.WORD_LIST, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def prompt_order(speaker_id):
    words = load_words()
    items = [(w["word_id"], w["word"], r) for r in range(1, config.REPETITIONS + 1) for w in words]
    random.Random(speaker_id).shuffle(items)
    return items


def clip_name(speaker_id, word_id, rep):
    return f"{speaker_id}_{word_id}_r{rep}.wav"


def parse_clip_name(filename):
    m = FILENAME_RE.match(os.path.basename(filename))
    if not m:
        return None
    return {"speaker": m.group(1), "word_id": m.group(2), "rep": int(m.group(3))}


def read_audio(path, sr=None):
    sr = sr or config.SAMPLE_RATE
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", path,
           "-f", "s16le", "-ac", "1", "-ar", str(sr), "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0, sr


def write_wav(path, audio, sr=None):
    sr = sr or config.SAMPLE_RATE
    if os.path.dirname(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    wavfile.write(path, sr, (np.clip(audio, -1, 1) * 32767).astype(np.int16))


# ------------------------------------------------------------------
# Acoustic analysis. Uses Praat (via parselmouth) for intensity, voicing
# and formants when it is installed; otherwise simple numpy versions.
# ------------------------------------------------------------------
try:
    import parselmouth
    HAVE_PRAAT = True
except ImportError:
    HAVE_PRAAT = False

HOP = 0.005   # seconds between analysis frames
_FORMANT_CACHE = {}


def _intensity(x, sr, snd=None):
    if snd is not None:
        it = snd.to_intensity(minimum_pitch=100.0, time_step=HOP)
        return np.array(it.xs()), np.array(it.values[0])
    win, hop = int(0.025 * sr), int(HOP * sr)
    n = max(1, 1 + (len(x) - win) // hop)
    t = (np.arange(n) * hop + win / 2) / sr
    e = np.array([np.mean(x[i * hop:i * hop + win] ** 2) for i in range(n)])
    return t, 10 * np.log10(e + 1e-10) + 94


def _voicing(x, sr, snd=None):
    if snd is not None:
        p = snd.to_pitch(time_step=HOP, pitch_floor=75.0, pitch_ceiling=500.0)
        return np.array(p.xs()), p.selected_array["frequency"] > 0
    win, hop = int(0.03 * sr), int(HOP * sr)
    lo, hi = int(sr / 500), int(sr / 75)
    n = max(1, 1 + (len(x) - win) // hop)
    t = (np.arange(n) * hop + win / 2) / sr
    peak = np.max(np.abs(x)) + 1e-9
    v = np.zeros(n, bool)
    for i in range(n):
        f = x[i * hop:i * hop + win]
        if np.max(np.abs(f)) < 0.05 * peak:
            continue
        f = f - f.mean()
        ac = np.correlate(f, f, "full")[len(f) - 1:]
        if ac[0] <= 0:
            continue
        v[i] = np.max(ac[lo:hi]) / ac[0] > 0.45
    return t, v


def _formant(snd, n, t):
    if snd is None:
        return np.nan
    key = id(snd)
    if key not in _FORMANT_CACHE:
        try:
            _FORMANT_CACHE[key] = snd.to_formant_burg(
                time_step=0.01, max_number_of_formants=5, maximum_formant=5500.0
            )
        except Exception:
            _FORMANT_CACHE[key] = None
    fmt = _FORMANT_CACHE[key]
    if fmt is None:
        return np.nan
    v = fmt.get_value_at_time(n, t)
    return float(v) if v == v else np.nan


def _spectrum(x, sr):
    if len(x) < 32:
        return np.nan, np.nan
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / sr)
    band = freqs >= 500
    tot = spec[band].sum() + 1e-12
    centroid = float((freqs[band] * spec[band]).sum() / tot)
    hf = float(spec[freqs >= 4000].sum() / tot)
    return centroid, hf


def extract_features(path):
    """Acoustic cues for one word clip. Returns a dict of numbers (NaN if not measurable)."""
    x, sr = read_audio(path)
    snd = parselmouth.Sound(x.astype(np.float64), sampling_frequency=sr) if HAVE_PRAAT else None
    feats = {}
    it, iv = _intensity(x, sr, snd)
    loud = np.where(iv > iv.max() - 25)[0]
    if len(loud) == 0:
        return feats
    start, end = it[loud[0]], it[loud[-1]]
    vt, vv = _voicing(x, sr, snd)
    inside = (vt >= start) & (vt <= end)
    vt, vv = vt[inside], vv[inside]
    # voicing onset = first of 3 voiced frames in a row
    v_on = next((vt[i] for i in range(len(vv) - 2) if vv[i] and vv[i + 1] and vv[i + 2]), np.nan)

    feats["duration_ms"] = (end - start) * 1000
    feats["noise_before_voicing_ms"] = max(0.0, (v_on - start) * 1000) if v_on == v_on else np.nan
    # how abruptly the sound starts: a burst (p, t, dʒ) rises fast, a fricative (f, θ, z) slowly
    seg = (it >= start - 0.02) & (it <= start + 0.03)
    if seg.sum() >= 3:
        feats["onset_rise_db_per_ms"] = float(np.max(np.diff(iv[seg])) / (HOP * 1000))
    # spectrum of the first 40 ms (the consonant)
    a = int(start * sr)
    feats["onset_centroid_hz"], feats["onset_hf_ratio"] = _spectrum(x[a:a + int(0.04 * sr)], sr)
    # how much quieter the onset is than the loudest point (v, z, f are weaker than vowels)
    first = (it >= start) & (it <= start + 0.05)
    feats["onset_intensity_dip_db"] = float(iv[first].mean() - iv.max()) if first.any() else np.nan
    # voicing at the start and end of the word
    n80 = max(1, int(0.08 / HOP))
    feats["voiced_frac_first_80ms"] = float(vv[:n80].mean()) if len(vv) else np.nan
    feats["voiced_frac_last_80ms"] = float(vv[-n80:].mean()) if len(vv) else np.nan
    # number of separate voiced stretches (an added vowel creates an extra one)
    runs, prev, gap = 0, False, 0
    for v in vv:
        if v and not prev and (runs == 0 or gap >= int(0.03 / HOP)):
            runs += 1
        gap = 0 if v else gap + 1
        prev = v
    feats["voiced_runs"] = runs
    # syllable-like intensity peaks
    w = (it >= start) & (it <= end)
    pk, _ = find_peaks(iv[w], prominence=3, distance=int(0.08 / HOP))
    feats["intensity_peaks"] = len(pk)
    # formants at the start of voicing and in the middle (w has a low, rising F2)
    if v_on == v_on and HAVE_PRAAT:
        feats["f2_onset_hz"] = _formant(snd, 2, v_on + 0.015)
        feats["f2_mid_hz"] = _formant(snd, 2, (v_on + end) / 2)
        feats["f2_rise_hz"] = feats["f2_mid_hz"] - feats["f2_onset_hz"]
        feats["f1_onset_hz"] = _formant(snd, 1, v_on + 0.015)
    _FORMANT_CACHE.clear()
    return feats


FEATURES = ["duration_ms", "noise_before_voicing_ms", "onset_rise_db_per_ms", "onset_centroid_hz",
            "onset_hf_ratio", "onset_intensity_dip_db", "voiced_frac_first_80ms",
            "voiced_frac_last_80ms", "voiced_runs", "intensity_peaks", "f2_onset_hz", "f2_mid_hz",
            "f2_rise_hz", "f1_onset_hz"]