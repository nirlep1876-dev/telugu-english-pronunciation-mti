"""Project D settings. Edit this file; you should not need to edit the scripts."""

REPETITIONS = 3            # each speaker says each word this many times
SAMPLE_RATE = 16000
CLIP_SECONDS = 2.0

# What a listener can choose for each contrast (first option = the target in English)
OPTIONS = {
    "v_w": ["v", "w", "ʋ", "b", "other"],
    "z_dz": ["z", "dʒ", "s", "other"],
    "f_p": ["f", "pʰ", "p", "other"],
    "th": ["θ", "ð", "t", "d", "t̪ʰ", "t̪", "d̪", "other"],
    "final_cluster": ["kept", "vowel added", "consonant dropped", "other"],
    "s_cluster": ["kept", "vowel before", "vowel inside", "other"],
}

# Age bands for the critical-period comparison (english_start_age in speakers.csv)
AGE_BANDS = [(0, 5, "before 6"), (6, 12, "6-12"), (13, 99, "13 or later")]

WORD_LIST = "word_list.csv"
SPEAKERS = "speakers.csv"
AUDIO_DIR = "data/audio"
PROMPT_DIR = "prompts"
LABEL_DIR = "labels"
RESULTS_DIR = "results"
MODEL = "models/classifier.joblib"
