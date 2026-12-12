"""Lightweight correspondence-reliability classifier (HistGradientBoosting on local tracking cues)."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from .feature_tracker import CUES, IMG_CUES, RANK_CUES

FEATURE_SETS = {"local": CUES, "global-only": IMG_CUES + ["frame_n"], "combined": CUES + IMG_CUES + ["frame_n"],
                "frame-relative": RANK_CUES + ["age", "row", "col"]}
NESTED = {"tracking only": ["fb_err", "lk_err"], "tracking + motion": ["fb_err", "lk_err", "flow_mag", "flow_dev"],
          "tracking + motion + position": ["fb_err", "lk_err", "flow_mag", "flow_dev", "row", "col", "dens"], "all 12 local cues": CUES}

def train_classifier(table, feats=CUES, label="inlier", seed=0):
    """Fit the reliability model on a match table (one row per match, columns = cues + label), as in the notebook."""
    return HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=31, random_state=seed).fit(table[feats].values, table[label].values)

def predict_reliability(model, cues):
    """cues: (N, 12) array in CUES order, as returned by KLTWithCues. Returns P(geometric inlier)."""
    return model.predict_proba(np.asarray(cues))[:, 1]
