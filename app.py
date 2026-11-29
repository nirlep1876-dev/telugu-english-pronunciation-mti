"""Stage 7: the web app.   Run:  streamlit run app.py

Say a word, and the app estimates which sound you produced and explains, in terms
of lips, teeth, tongue and vocal folds, how it differs from the reference sound.
Needs: pip install streamlit  (and a trained model from 6_train_classifier.py)
"""
import os
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from common import extract_features, load_words, read_audio
from feedback import DISCLAIMER, explain
from model_utils import load_model, predict

st.set_page_config(page_title="Hear the difference", page_icon="🗣️", layout="centered")
st.title("Hear the difference")
st.caption("A Language and Mind course project: how our first language shapes the way we say English sounds.")
st.info(DISCLAIMER)

models = load_model()
if models is None:
    st.warning("No trained model yet. Run 6_train_classifier.py first.")
    st.stop()

words = [w for w in load_words() if w["contrast"] in models]
labels = {f"{w['word']}   (sound to listen for: {w['target']})": w for w in words}
choice = st.selectbox("1. Choose a word", list(labels))
w = labels[choice]

st.write("2. Say the word once, clearly, then stop the recording.")
audio_bytes = None
if hasattr(st, "audio_input"):
    rec = st.audio_input("Record")
    if rec is not None:
        audio_bytes = rec.getvalue()
up = st.file_uploader("...or upload a recording (wav, m4a, mp3)", type=["wav", "m4a", "mp3", "ogg", "webm"])
if up is not None:
    audio_bytes = up.getvalue()

if audio_bytes:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".audio") as f:
        f.write(audio_bytes)
        path = f.name
    try:
        feats = extract_features(path)
        probs = predict(models, w["contrast"], w["target"], feats)
        x, sr = read_audio(path)
    finally:
        os.unlink(path)
    if not feats or probs is None:
        st.error("Could not analyse that recording. Try again in a quieter place, a little closer to the mic.")
        st.stop()

    heard = next(iter(probs))
    headline, body = explain(w["contrast"], w["target"], heard)
    st.subheader("3. What the app heard")
    st.markdown(f"**{headline}**")
    if body:
        st.write(body)
    st.write("How confident the app is:")
    st.bar_chart({k: round(100 * v, 1) for k, v in probs.items()})
    if max(probs.values()) < 0.6:
        st.caption("The app is not sure. Automatic analysis of single words is approximate; "
                   "a trained listener is more reliable.")

    with st.expander("See your recording (waveform and spectrogram)"):
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 4), sharex=True)
        t = np.arange(len(x)) / sr
        a1.plot(t, x, lw=0.5)
        a1.set_ylabel("amplitude")
        a2.specgram(x, Fs=sr, NFFT=512, noverlap=384, cmap="magma")
        a2.set_ylabel("frequency (Hz)")
        a2.set_xlabel("time (s)")
        st.pyplot(fig)
        st.caption("Friction (f, s, z, θ) shows as fuzzy high-frequency noise; a stop (p, t, d) shows as a "
                   "silent gap or a sharp vertical line (the burst); vowels show as dark horizontal bands.")

st.divider()
st.caption(DISCLAIMER)
