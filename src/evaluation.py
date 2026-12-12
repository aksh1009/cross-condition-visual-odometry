"""Per-frame ROC-AUC, calibration error, paired block bootstrap and Holm correction.

Generated from notebooks/reliability_vo.ipynb (same definitions as the notebook)."""

import numpy as np
from sklearn.metrics import roc_auc_score


def per_frame_auc(t, score, label="inlier"):
    a = []
    for _, g in t.assign(_s=score).groupby("frame"):
        y = g[label].values
        if y.sum() >= 5 and (~y).sum() >= 5: a.append(roc_auc_score(y, g._s.values))
    return (np.mean(a) if a else np.nan), len(a)

def frame_aucs(t, score, label="inlier"):
    out = {}
    for f, g in t.assign(_s=score).groupby("frame"):
        y = g[label].values
        if y.sum() >= 5 and (~y).sum() >= 5: out[f] = roc_auc_score(y, g._s.values)
    return out

def block_boot(df, col, blk=10, B=2000, seed=0):
    d = df.assign(_b=df["cond"].astype(str) + "_" + ((df["frame"] - df.groupby("cond")["frame"].transform("min")) // blk).astype(str))
    g_ = list(d.groupby("_b").indices.values()); v = d[col].values; rng_ = np.random.default_rng(seed)
    bs = np.array([v[np.concatenate([g_[i] for i in rng_.integers(0, len(g_), len(g_))])].mean() for _ in range(B)])
    p = max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1 / B)
    return v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), p

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for i, j in enumerate(o): run = max(run, (m - i) * p[j]); adj[j] = min(run, 1.0)
    return adj

def ece(p, y, bins=10):
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m_ = (p >= lo) & (p < hi) if hi < 1 else (p >= lo)
        if m_.sum(): e += m_.mean() * abs(p[m_].mean() - y[m_].mean())
    return e
