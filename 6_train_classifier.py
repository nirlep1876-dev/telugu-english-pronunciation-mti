"""Stage 6: train one classifier per contrast to predict what listeners heard.

Usage:  python 6_train_classifier.py
Uses results/features.csv + results/labels_final.csv. Accuracy is measured on
speakers the model has NOT seen (leave-one-speaker-out), which is the honest
test for an app that new users will try. Saves models/classifier.joblib and
results/classifier_accuracy.csv + results/confusion_<contrast>.csv.
"""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from common import FEATURES
from model_utils import feature_vector

R = config.RESULTS_DIR
MIN_PER_CLASS = 5


def main():
    lab = pd.read_csv(os.path.join(R, "labels_final.csv"))
    feat = pd.read_csv(os.path.join(R, "features.csv"))
    d = lab.merge(feat.drop(columns=["word_id"]), on="file")
    models, report = {}, []
    for c, sub in d.groupby("contrast"):
        y = sub["label"].astype(str).copy()
        rare = y.value_counts()[lambda s: s < MIN_PER_CLASS].index
        y[y.isin(rare)] = "other"
        if y.nunique() < 2:
            print(f"{c}: only one realisation heard - nothing to learn, skipped.")
            continue
        X = np.array([feature_vector(r, c, r["target"]) for r in sub.to_dict("records")], dtype=float)
        groups = sub["speaker"].values
        pipe = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                             LogisticRegression(max_iter=3000, class_weight="balanced"))
        if len(set(groups)) >= 3:
            cv, how = LeaveOneGroupOut(), "leave-one-speaker-out"
        else:
            k = min(5, int(y.value_counts().min()))
            if k < 2:
                print(f"{c}: too little data to test (fine for a dry run) - model trained without testing.")
                pipe.fit(X, y)
                models[c] = {"pipeline": pipe, "features": FEATURES + ["target_code"]}
                continue
            cv, how = StratifiedKFold(n_splits=k), "k-fold (fewer than 3 speakers!)"
        pred = cross_val_predict(pipe, X, y, cv=cv, groups=groups if isinstance(cv, LeaveOneGroupOut) else None)
        acc, bacc = accuracy_score(y, pred), balanced_accuracy_score(y, pred)
        base = y.value_counts(normalize=True).iloc[0]
        report.append({"contrast": c, "clips": len(y), "classes": " / ".join(sorted(y.unique())),
                       "accuracy_%": round(100 * acc, 1), "balanced_accuracy_%": round(100 * bacc, 1),
                       "always_guess_most_common_%": round(100 * base, 1), "evaluation": how})
        labels = sorted(y.unique())
        pd.DataFrame(confusion_matrix(y, pred, labels=labels), index=[f"heard {l}" for l in labels],
                     columns=[f"predicted {l}" for l in labels]).to_csv(os.path.join(R, f"confusion_{c}.csv"))
        pipe.fit(X, y)
        models[c] = {"pipeline": pipe, "features": FEATURES + ["target_code"]}
        print(f"{c:<14} accuracy {100 * acc:5.1f}%  (balanced {100 * bacc:5.1f}%, "
              f"guessing the most common answer {100 * base:5.1f}%)")
    pd.DataFrame(report).to_csv(os.path.join(R, "classifier_accuracy.csv"), index=False)
    os.makedirs(os.path.dirname(config.MODEL), exist_ok=True)
    joblib.dump(models, config.MODEL)
    print(f"Saved {len(models)} models to {config.MODEL}. Results in {R}/classifier_accuracy.csv")


if __name__ == "__main__":
    main()
