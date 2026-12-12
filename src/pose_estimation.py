"""Scale-free relative pose: RANSAC / MAGSAC++ / PROSAC / verified variants, optional (weighted) Huber Sampson refinement.

Generated from notebooks/reliability_vo.ipynb (same definitions as the notebook)."""

import re
import numpy as np, cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
from .feature_tracker import MIN_MATCHES
from .spatial_sampling import spatial_order


def angle_deg(R): return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))

def skew(t): return np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])

def sampson_signed(E, a, b):
    x0, x1 = np.c_[a, np.ones(len(a))], np.c_[b, np.ones(len(b))]; Ex0, Etx1 = x0 @ E.T, x1 @ E
    return np.sum(x1 * Ex0, 1) / np.sqrt(np.maximum(Ex0[:, 0] ** 2 + Ex0[:, 1] ** 2 + Etx1[:, 0] ** 2 + Etx1[:, 1] ** 2, 1e-15))

def solve_E(a, b, method, f, thr=1.0):
    try: E, _ = cv2.findEssentialMat(a, b, np.eye(3), method=method, prob=0.999, threshold=thr / f)
    except cv2.error: return None
    return None if E is None or E.shape[0] < 3 else E[:3]

def refine(R0, t0, a, b, w, f):
    # Huber-robust Sampson refinement; t parameterised in the tangent plane of t0 (no singularity for forward motion)
    t0 = t0 / np.linalg.norm(t0); e1 = np.cross(t0, [1, 0, 0] if abs(t0[0]) < 0.9 else [0, 1, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(t0, e1)
    r0 = Rot.from_matrix(R0).as_rotvec(); sw = np.sqrt(w)
    def unpack(x):
        t = t0 + x[3] * e1 + x[4] * e2; return Rot.from_rotvec(r0 + x[:3]).as_matrix(), t / np.linalg.norm(t)
    def res(x):
        R, t = unpack(x); return sw * sampson_signed(skew(t) @ R, a, b) * f
    return unpack(least_squares(res, np.zeros(5), loss="huber", f_scale=1.0, max_nfev=60).x)

def estimate(fr, K, method, score=None, min_inliers=30, size=(1241, 376)):
    # returns (status, R, t)
    if fr["starved"] or len(fr["p0"]) < MIN_MATCHES: return "starved", None, None
    Ki, f = np.linalg.inv(K), K[0, 0]
    a = (np.c_[fr["p0"], np.ones(len(fr["p0"]))] @ Ki.T)[:, :2]; b = (np.c_[fr["p1"], np.ones(len(fr["p1"]))] @ Ki.T)[:, :2]
    base = method.split(" +")[0]
    if base == "RANSAC": E = solve_E(a, b, cv2.RANSAC, f)
    elif base == "MAGSAC++": E = solve_E(a, b, cv2.USAC_MAGSAC, f)
    else:
        gm_ = re.search(r"-grid(\d+)x(\d+)$", base)
        o = spatial_order(score, fr["p1"], *size, *((int(gm_.group(1)), int(gm_.group(2))) if gm_ else (8, 4))) if "-grid" in base else np.argsort(-score)
        E = solve_E(a[o], b[o], cv2.USAC_PROSAC, f)
        if base.startswith("verified"):
            cands = [e for e in (E, solve_E(a, b, cv2.USAC_MAGSAC, f)) if e is not None]
            E = max(cands, key=lambda e: (np.abs(sampson_signed(e, a, b)) < 1.0 / f).sum()) if cands else None
    if E is None: return "failed", None, None
    inl = (np.abs(sampson_signed(E, a, b)) < 1.0 / f).astype(np.uint8)
    n, R, t, _ = cv2.recoverPose(E, a, b, np.eye(3), mask=inl.copy())
    if n < min_inliers: return "failed", None, None
    t = t.ravel()
    if "refine" in method:
        m2 = np.abs(sampson_signed(skew(t) @ R, a, b)) < 2.0 / f
        if m2.sum() >= 15:
            w = score[m2] if "weighted" in method else np.ones(m2.sum())
            R, t = refine(R, t, a[m2], b[m2], np.clip(w, 0.05, 1), f)
    return "valid", R, t

def summarize(d):
    # Denominator = ALL frames of the block (starved and failed included). Error statistics are over valid estimates only.
    v = d.status == "valid"
    acc = v & (d.rot < 0.5) & (d.tdir < 5)
    cat = v & ((d.tdir > 10) | (d.rot > 2))
    return dict(frames=len(d), evaluated_valid=int(v.sum()), coverage=v.mean(),
                starved=int((d.status == "starved").sum()), failed=int((d.status == "failed").sum()),
                starved_rate=(d.status == "starved").mean(), failed_rate=(d.status == "failed").mean(),
                valid_rate=v.mean(), accurate_rate=acc.mean(), catastrophic=int(cat.sum()), catastrophic_rate=cat.mean(),
                median_rot=d.rot[v].median(), mean_rot=d.rot[v].mean(), median_tdir=d.tdir[v].median(), mean_tdir=d.tdir[v].mean(),
                ms_per_frame=d.ms_per_frame.iloc[0])
