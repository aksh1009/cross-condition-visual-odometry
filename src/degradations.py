"""Synthetic, controlled image degradations (not physically complete weather simulations).

Generated from notebooks/reliability_vo.ipynb (same definitions as the notebook)."""

import numpy as np, cv2


def fog(img, beta, K, A=225.0):
    # Koschmieder model; depth from a flat-ground prior (camera 1.65 m high), 40 m cap above the horizon
    y = np.arange(img.shape[0], dtype=np.float32)[:, None]; yh = K[1, 2]
    depth = np.where(y > yh + 2, 1.65 * K[1, 1] / np.maximum(y - yh, 1e-3), 40.0)
    t = np.exp(-beta * np.minimum(depth, 40.0))
    return np.clip(img * t + A * (1 - t), 0, 255).astype(np.uint8)

def night(img, gain, read_sigma, rng):
    # low light: gamma 1.4 and a gain < 1, then Poisson shot noise + Gaussian read noise
    x = 255 * (img / 255.0) ** 1.4 * gain
    x = rng.poisson(np.maximum(x, 0) * 2) / 2 + rng.normal(0, read_sigma, x.shape)
    return np.clip(x, 0, 255).astype(np.uint8)

def motion_blur(img, L, rng):
    k = np.zeros((L, L), np.float32); k[L // 2, :] = 1
    M = cv2.getRotationMatrix2D((L / 2 - .5, L / 2 - .5), rng.uniform(-10, 10), 1)
    k = cv2.warpAffine(k, M, (L, L)); k /= k.sum()
    return cv2.filter2D(img, -1, k)

def rain(img, n_streaks, n_drops, i, lv, length=25, angle=15):
    h, w = img.shape; rng = np.random.default_rng(1000 * lv + i)
    s = np.zeros((h, w), np.float32)
    dx, dy = int(length * np.sin(np.radians(angle))), int(length * np.cos(np.radians(angle)))
    for x, y in zip(rng.integers(0, w, n_streaks), rng.integers(0, h, n_streaks)):
        cv2.line(s, (int(x), int(y)), (int(x) + dx, int(y) + dy), 1.0, 1)
    s = cv2.GaussianBlur(s, (3, 3), 0) * 120
    d = np.random.default_rng(lv)                              # lens drops persist and slide down
    cx, cy0 = d.uniform(0, w, n_drops), d.uniform(0, h, n_drops)
    r, sp = d.uniform(12, 40, n_drops), d.uniform(.1, .6, n_drops)
    cy = (cy0 + sp * i) % (h + 80) - 40
    m = np.zeros((h, w), np.float32)
    for x, y, rr in zip(cx, cy, r):
        cv2.ellipse(m, (int(x), int(y)), (int(rr), int(rr * 1.2)), 0, 0, 360, 1.0, -1)
    m = cv2.GaussianBlur(m, (0, 0), 3)
    refr = cv2.flip(cv2.GaussianBlur(img, (0, 0), 9), 0).astype(np.float32) * .8 + 50
    base = cv2.GaussianBlur(img, (0, 0), 1.0).astype(np.float32) * .75 + 45
    return np.clip(base * (1 - m) + refr * m + s, 0, 255).astype(np.uint8)

def snow(img, n, i, lv):
    h, w = img.shape; rng = np.random.default_rng(5000 + 1000 * lv + i)
    out = img.astype(np.float32) * 0.7 + 60
    fl = np.zeros((h, w), np.float32)
    for x, y, r in zip(rng.integers(0, w, n), rng.integers(0, h, n), rng.integers(1, 4, n)):
        cv2.circle(fl, (int(x), int(y)), int(r), 1.0, -1)
    fl = cv2.GaussianBlur(fl, (0, 0), 1.2)
    return np.clip(out * (1 - fl) + 250 * fl, 0, 255).astype(np.uint8)

def jpeg(img, q):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)

def _glare(img, strength, i, gain, peak, spread):
    h, w = img.shape
    cx, cy = w * (0.6 + 0.15 * np.sin(i / 40)), h * 0.15      # slowly moving sun position
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (spread * w) ** 2))
    return np.clip(img.astype(np.float32) * (1 + gain * strength) + peak * strength * g, 0, 255).astype(np.uint8)

def glare(img, strength, i):        # global brightening 1 + 0.4 s, sun hotspot 280 s with spread 0.23 W
    return _glare(img, strength, i, gain=0.40, peak=280, spread=0.23)

TRAIN_FAMILIES = {"fog": [0.02, 0.04, 0.08], "night": [(0.55, 2.0), (0.38, 4.0), (0.25, 6.0)],
                  "blur": [5, 11, 21], "rain": [(300, 8), (800, 25), (1600, 50)]}

NOVEL_FAMILIES = {"snow": [800, 2000, 4000], "jpeg": [20, 10, 5], "glare": [0.4, 0.8, 1.1]}

ALL_FAMILIES = {**TRAIN_FAMILIES, **NOVEL_FAMILIES}

LEVEL = ["light", "medium", "heavy"]

def degrade(img, kind, lv, i, K):
    if kind == "clean": return img
    p, rng = ALL_FAMILIES[kind][lv], np.random.default_rng(1000 * lv + i)
    if kind == "fog":   return fog(img, p, K)
    if kind == "night": return night(img, *p, rng)
    if kind == "blur":  return motion_blur(img, p, rng)
    if kind == "rain":  return rain(img, *p, i, lv)
    if kind == "snow":  return snow(img, p, i, lv)
    if kind == "jpeg":  return jpeg(img, p)
    if kind == "glare": return glare(img, p, i)
