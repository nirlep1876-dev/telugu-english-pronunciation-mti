"""Load the trained classifier and predict for one clip."""
import os

import joblib
import numpy as np

import config
from common import FEATURES


def feature_vector(feats, contrast, target):
    opts = config.OPTIONS[contrast]
    tcode = opts.index(target) if target in opts else -1
    return [feats.get(k, np.nan) if feats.get(k, "") != "" else np.nan for k in FEATURES] + [tcode]


def load_model():
    if not os.path.exists(config.MODEL):
        return None
    return joblib.load(config.MODEL)


def predict(models, contrast, target, feats):
    """Return {realisation: probability}, most likely first, or None if no model."""
    m = models.get(contrast) if models else None
    if m is None:
        return None
    X = np.array([feature_vector(feats, contrast, target)], dtype=float)
    proba = m["pipeline"].predict_proba(X)[0]
    out = dict(zip(m["pipeline"].classes_, proba))
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))
