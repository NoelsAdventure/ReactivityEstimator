"""Our estimator: a standardised, class-balanced logistic regression on [frozen encoder latent | 12 visual-cue features],
trained on the rule-v3 + veto labels of the 3,672 heuristic people (ours.labels.heuristic_set_labels) and applied to new people.
P(avoid) >= threshold -> avoid. The survey evaluation picks the threshold on the survey training recordings of each fold
(p2r_improve.run_fixed); 0.63 is the value chosen on all 399 survey people (used only for display, e.g. the timeline video).
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

C, MAX_ITER = 0.3, 2000


def make_classifier():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=MAX_ITER, class_weight="balanced", C=C))


def fit(latent, cues, labels):
    """latent [N, 256], cues [N, 12] or None, labels [N] (0/1). Returns the fitted classifier."""
    X = latent if cues is None else np.hstack([latent, cues])
    return make_classifier().fit(X, labels)


def predict_proba(clf, latent, cues=None):
    X = latent if cues is None else np.hstack([latent, cues])
    return clf.predict_proba(X)[:, 1]
