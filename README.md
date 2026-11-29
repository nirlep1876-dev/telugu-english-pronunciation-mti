# Mother-Tongue Influence on English Pronunciation (Telugu Speakers)

This repository contains the code, speaker metadata (anonymised by ID), acoustic feature tables, listener label files, trained contrast classifiers, and Streamlit web application for studying how Telugu mother-tongue phonology and syllable structure relate to English pronunciation across six target contrasts (`v / w`, `z / dʒ`, `f / pʰ`, `th`, final consonant clusters, and initial `s` + consonant clusters).

## Framing & Privacy

* **Legitimate variety framing:** Indian English is a legitimate variety of English with its own consistent sound system. The analysis and web app describe articulatory differences (lips, teeth, tongue, vocal folds) and phonological background rather than judging correctness or fluency.
* **Privacy & anonymisation:** Participants are identified only by speaker codes (`S01`, `S02`, ...) with no names in the repository. In the Streamlit app, recordings are written to a temporary file, analysed locally, and deleted immediately without being stored.
* **No audio on GitHub:** Raw `.m4a` recordings and split `.wav` clips under `data/audio/` are kept strictly on a private team drive and are excluded from GitHub.

## Setup (Fresh Laptop)

1. Install **Python 3.10 or newer**.
2. Install **ffmpeg** and open a new terminal:
   * Windows: `winget install ffmpeg`
   * macOS: `brew install ffmpeg`
   * Ubuntu/Debian: `sudo apt install ffmpeg`
3. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   *(Includes `praat-parselmouth`, `scikit-learn`, and `streamlit`.)*

## Pipeline & Usage

Run commands from the project root folder:

```bash
# 1. Generate shuffled prompt sheets (36 words x 3 reps = 108 prompts per speaker)
python 1_make_prompts.py S01 S02 ...

# 2. Record on laptop OR split a continuous phone recording into 108 clips
python 2_record.py S01
python 2b_split_phone_recording.py data/audio/Speaker_S01.m4a

# 3. Extract acoustic cues using parselmouth -> results/features.csv
python 3_extract_features.py

# 4. Blind labelling by two independent listeners (L1 then L2), then combine & resolve
python 4_listen_and_label.py L1
python 4_listen_and_label.py L2
python 4b_combine_labels.py

# 5. Generate substitution tables, age-of-learning comparisons, and charts -> results/
python 5_analyze.py

# 6. Train per-contrast classifiers with leave-one-speaker-out evaluation
python 6_train_classifier.py

# 7. Launch the interactive feedback web app
streamlit run app.py
```

## Key Files to Customize & Inspect

* `speakers.csv`: Anonymised speaker metadata (`speaker_id`, `gender`, `age_band`, `mother_tongue`, `schooling_medium`, `english_start_age`, `is_reference`, `consent_signed`).
* `feedback.py`: Non-judgmental, articulator-focused explanations for `(contrast, target, heard)` pairs used by `app.py`.
* `results/`: Output tables, agreement metrics, figures, acoustic features (`features.csv`), combined labels (`labels_final.csv`), and classifier evaluation results (`classifier_accuracy.csv`).
* `models/classifier.joblib`: Saved per-contrast models used by `app.py`.