"""FAST + pyramidal KLT tracker with per-match reliability cues; geometric labels from ground-truth epipolar geometry.

Generated from notebooks/reliability_vo.ipynb (same definitions as the notebook)."""

import numpy as np, pandas as pd, cv2
from scipy.spatial import cKDTree
from .degradations import degrade

THRESHOLDS = [0.5, 1.0, 2.0]

MIN_MATCHES = 10
CUES = ["fb_err", "lk_err", "min_eig", "loc_std", "loc_std_prev", "grad_cur", "age", "row", "col", "flow_mag", "flow_dev", "dens"]
IMG_CUES = ["img_bright", "img_contrast", "img_sharp", "img_noise", "img_sat"]

def local_std(img, k=9):
    f = img.astype(np.float32); m = cv2.blur(f, (k, k)); m2 = cv2.blur(f * f, (k, k))
    return np.sqrt(np.maximum(m2 - m * m, 0))

def at(mapimg, pts):
    x = np.clip(pts[:, 0].round().astype(int), 0, mapimg.shape[1] - 1)
    y = np.clip(pts[:, 1].round().astype(int), 0, mapimg.shape[0] - 1)
    return mapimg[y, x]

def image_cues(img):
    s = cv2.resize(img, None, fx=.5, fy=.5).astype(np.float32)
    M = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    return dict(img_bright=s.mean(), img_contrast=s.std(),
                img_sharp=np.log1p(cv2.Laplacian(s, cv2.CV_32F).var()),
                img_noise=np.sqrt(np.pi / 2) * np.abs(cv2.filter2D(s, -1, M)).mean() / 6,
                img_sat=float((s >= 250).mean() + (s <= 5).mean()))

class KLTWithCues:
    def __init__(self, n=2000, min_tracks=1000):
        self.fast = cv2.FastFeatureDetector_create(threshold=20); self.n, self.min_tracks = n, min_tracks
        self.prev = self.pts = self.age = None
        self.lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

    def detect(self, img):
        k = sorted(self.fast.detect(img), key=lambda k: -k.response)[: self.n]
        return np.float32([p.pt for p in k]).reshape(-1, 1, 2)

    def __call__(self, img):
        out = None
        if self.pts is not None and len(self.pts) > 8:
            p1, st, err = cv2.calcOpticalFlowPyrLK(self.prev, img, self.pts, None, **self.lk)
            p0r, st2, _ = cv2.calcOpticalFlowPyrLK(img, self.prev, p1, None, **self.lk)
            h, w = img.shape
            fb = np.linalg.norm(self.pts - p0r, axis=2).ravel()
            ok = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 2.0)
            ok &= (p1[:, 0, 0] >= 0) & (p1[:, 0, 0] < w) & (p1[:, 0, 1] >= 0) & (p1[:, 0, 1] < h)
            a, b = self.pts[ok].reshape(-1, 2), p1[ok].reshape(-1, 2)
            out = (a, b, None)                         # too few matches for cues: reported as starved
            if len(a) >= MIN_MATCHES:
                flow = b - a
                gm = np.sqrt(cv2.Sobel(img, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(img, cv2.CV_32F, 0, 1) ** 2)
                d, idx = cKDTree(a).query(a, k=9)
                med = np.median(flow[idx[:, 1:]], axis=1)
                cues = np.column_stack([
                    fb[ok], err.ravel()[ok], np.log1p(at(cv2.cornerMinEigenVal(self.prev, 5), a) * 1e3),
                    at(local_std(img), b), at(local_std(self.prev), a), np.log1p(at(gm, b)),
                    np.minimum(self.age[ok], 30), b[:, 1] / h, np.abs(b[:, 0] / w - 0.5),
                    np.linalg.norm(flow, axis=1), np.linalg.norm(flow - med, axis=1), d[:, -1]]).astype(np.float32)
                out = (a, b, cues)
            self.pts, self.age = p1[ok].reshape(-1, 1, 2), self.age[ok] + 1
        if self.pts is None or len(self.pts) < self.min_tracks:
            self.pts = self.detect(img); self.age = np.zeros(len(self.pts))
        self.prev = img
        return out

def sampson_px(p0, p1, R, t, K):
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    Ki = np.linalg.inv(K); Fm = Ki.T @ (tx @ R) @ Ki
    x0, x1 = np.c_[p0, np.ones(len(p0))], np.c_[p1, np.ones(len(p1))]
    Fx0, Ftx1 = x0 @ Fm.T, x1 @ Fm
    return np.sqrt(np.sum(x1 * Fx0, 1) ** 2 / np.maximum(Fx0[:, 0] ** 2 + Fx0[:, 1] ** 2 + Ftx1[:, 0] ** 2 + Ftx1[:, 1] ** 2, 1e-12))

def collect(S, kind, lv, start, end):
    # Track frames [start, end) of one (degraded) sequence with a FRESH tracker (no state shared between blocks).
    fe, frames = KLTWithCues(), []
    for i in range(start, end):
        img = degrade(S["imgs"][i], kind, lv, i, S["K"]); r = fe(img)
        if i == start: continue
        Tgt = np.linalg.inv(S["GT"][i]) @ S["GT"][i - 1]; s = np.linalg.norm(Tgt[:3, 3])
        rec = dict(i=i, Tgt=Tgt, ic=image_cues(img), n=0 if r is None else len(r[0]))
        if r is None or r[2] is None:
            rec.update(p0=np.zeros((0, 2), np.float32), p1=np.zeros((0, 2), np.float32),
                       cues=np.zeros((0, len(CUES)), np.float32), sd=np.zeros(0), starved=True)
        else:
            a, b, c = r
            sd = sampson_px(a, b, Tgt[:3, :3], Tgt[:3, 3] / s, S["K"]) if s > 0.01 else np.full(len(a), np.nan)
            rec.update(p0=a, p1=b, cues=c, sd=sd, starved=False)
        frames.append(rec)
    return frames

RANK_SRC = ["fb_err", "lk_err", "min_eig", "loc_std", "loc_std_prev", "grad_cur", "flow_dev", "dens", "flow_mag"]

RANK_CUES = [c + "_rank" for c in RANK_SRC]

def frame_df(f):
    d = pd.DataFrame(f["cues"], columns=CUES)
    for k, v in f["ic"].items(): d[k] = v
    d["frame_n"] = len(f["p0"])
    for c in RANK_SRC: d[c + "_rank"] = d[c].rank(pct=True).values      # position of the cue within its own frame
    return d

def to_table(frames, cond):
    parts = []
    for f in frames:
        if len(f["p0"]) == 0: continue
        d = frame_df(f); d["sampson"] = f["sd"]; d["frame"] = f["i"]; d["cond"] = cond
        parts.append(d)
    t = pd.concat(parts, ignore_index=True)
    t = t[t.sampson.notna()].reset_index(drop=True)
    for th in THRESHOLDS: t[f"inl_{th}"] = t.sampson < th
    t["inlier"] = t["inl_1.0"]
    return t
