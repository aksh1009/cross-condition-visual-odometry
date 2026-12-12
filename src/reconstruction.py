"""Scale-ambiguous two-view sparse triangulation (unit baseline; never metric).

Generated from notebooks/reliability_vo.ipynb (same definitions as the notebook)."""

import numpy as np, cv2
from .pose_estimation import sampson_signed, skew

REPROJ_MAX, MIN_PARALLAX = 1.0, 0.5


def proj(P, X):
    x = np.c_[X, np.ones(len(X))] @ P.T
    return x[:, :2] / x[:, 2:3]

def triangulate(p0, p1, K, R, t):
    t = t / np.linalg.norm(t)                          # unit baseline (scale-ambiguous)
    P1, P2 = K @ np.c_[np.eye(3), np.zeros(3)], K @ np.c_[R, t]
    with np.errstate(all="ignore"):
        Xh = cv2.triangulatePoints(P1, P2, p0.T.astype(np.float64), p1.T.astype(np.float64))
        X = (Xh[:3] / Xh[3]).T
        z1, z2 = X[:, 2], (X @ R.T + t)[:, 2]
        err = np.maximum(np.linalg.norm(proj(P1, X) - p0, axis=1), np.linalg.norm(proj(P2, X) - p1, axis=1))
        C2 = -R.T @ t; r1, r2 = X, X - C2
        par = np.degrees(np.arccos(np.clip(np.sum(r1 * r2, 1) / (np.linalg.norm(r1, axis=1) * np.linalg.norm(r2, axis=1)), -1, 1)))
    return X, z1, z2, np.nan_to_num(err, nan=1e9), np.nan_to_num(par, nan=0.0)

def pose_inliers(fr, K, R, t):
    Ki, f = np.linalg.inv(K), K[0, 0]
    a = (np.c_[fr["p0"], np.ones(len(fr["p0"]))] @ Ki.T)[:, :2]; b = (np.c_[fr["p1"], np.ones(len(fr["p1"]))] @ Ki.T)[:, :2]
    return np.abs(sampson_signed(skew(t) @ R, a, b)) < 1.0 / f

def reconstruct(fr, K, R, t, use):
    # use: boolean mask of matches to triangulate. Returns the cloud, the filter counts and the kept mask (over `use`).
    p0, p1 = fr["p0"][use].astype(np.float64), fr["p1"][use].astype(np.float64)
    X, z1, z2, err, par = triangulate(p0, p1, K, R, t)
    m1 = (z1 > 0) & (z2 > 0); m2 = m1 & (err < REPROJ_MAX); m3 = m2 & (par >= MIN_PARALLAX)
    return dict(X=X, err=err, par=par, keep=m3, n_in=int(use.sum()), n_cheir=int(m1.sum()), n_reproj=int(m2.sum()), n_final=int(m3.sum()))

def gt_depth_error(fr, K, use, rec):
    # evaluation only: same matches triangulated with GT rotation + GT translation DIRECTION (unit length), one median scale alignment
    Tgt = fr["Tgt"]; s = np.linalg.norm(Tgt[:3, 3])
    if s < 0.01 or rec["n_final"] < 5: return np.nan
    Xr, zr, zr2, _, par_r = triangulate(fr["p0"][use].astype(np.float64), fr["p1"][use].astype(np.float64), K, Tgt[:3, :3], Tgt[:3, 3] / s)
    ok = rec["keep"] & (zr > 0) & (zr2 > 0) & (par_r >= MIN_PARALLAX)
    if ok.sum() < 5: return np.nan
    z, zr_ = rec["X"][ok, 2], zr[ok]; k = np.median(zr_ / z)
    return float(np.median(np.abs(k * z - zr_) / zr_))
