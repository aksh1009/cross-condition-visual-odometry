"""Step 1 of the README figures: track one unseen-snow KITTI frame, train a compact model, cache inputs.
Usage: python docs/assets/make_figure_inputs.py OUT_DIR   (then: python docs/assets/draw_figures.py OUT_DIR/state.pkl results/tables docs/assets)"""
import os, sys, numpy as np, cv2, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
os.environ.setdefault("KITTI_ROOT", "./data/kitti")
from src import data_loader as dl
from src.degradations import degrade, TRAIN_FAMILIES
from src.feature_tracker import collect, to_table, CUES
from src.reliability_model import train_classifier, predict_reliability
from src.pose_estimation import estimate
from src.spatial_sampling import spatial_order
from src.reconstruction import pose_inliers, reconstruct
from sklearn.metrics import roc_auc_score

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.titleweight": "bold"})
S = dl.load_sequence("00", 900); K = S["K"]; H, W = S["imgs"][0].shape
BOREAS = {"snow": "boreas-2021-01-26-11-22/frames_4750_200.npz", "rain": "boreas-2021-04-29-15-55/frames_3600_200.npz",
          "night": "boreas-2021-09-14-20-00/frames_2450_200.npz", "overcast": "boreas-2021-04-15-18-55/frames_3750_200.npz"}
B = {k: np.load(os.path.join(os.environ.get("BOREAS_CACHE", "./vo_results/boreas"), v))["imgs"] for k, v in BOREAS.items()}

# illustrative model: training families on frames 0-150, never snow
tabs = []
for fam in TRAIN_FAMILIES:
    for lv in (0, 1, 2): tabs.append(to_table(collect(S, fam, lv, 0, 150), f"{fam}-{lv}"))
tabs.append(to_table(collect(S, "clean", 0, 0, 150), "clean"))
import pandas as pd
model = train_classifier(pd.concat(tabs, ignore_index=True))

# test frame: unseen snow (medium) in the test block
FR = collect(S, "snow", 1, 780, 870)
def fauc(fr, s):
    y = fr["sd"] < 1.0
    return roc_auc_score(y, s) if 5 <= y.sum() <= len(y) - 5 else np.nan
cand = []
for fr in FR:
    if fr["starved"] or len(fr["p0"]) < 200: continue
    sl, sf = predict_reliability(model, fr["cues"]), -fr["cues"][:, 0]
    y = fr["sd"] < 1.0
    if (~y).mean() < 0.15: continue
    cand.append((fauc(fr, sl) - fauc(fr, sf), fr["i"]))
gap, I = max(cand); fr = next(f for f in FR if f["i"] == I)
img_snow = degrade(S["imgs"][I], "snow", 1, I, K)
s_rel, s_fb = predict_reliability(model, fr["cues"]), -fr["cues"][:, 0]
inl = fr["sd"] < 1.0
print("frame", I, "outlier rate", round(1 - inl.mean(), 3), "AUC learned", round(fauc(fr, s_rel), 3), "FB", round(fauc(fr, s_fb), 3))

def show(ax, img, title=None, sub=None):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    if title: ax.set_title(title, fontsize=12, loc="left")
    if sub: ax.text(0.01, 0.04, sub, transform=ax.transAxes, color="white", fontsize=9, va="bottom",
                    bbox=dict(facecolor="black", alpha=0.6, pad=2, edgecolor="none"))

CMAP = plt.get_cmap("RdYlGn")

st, R, t = estimate(fr, K, "verified-rel-grid", s_rel, size=(W, H))
pin = pose_inliers(fr, K, R, t)
first = spatial_order(s_rel, fr["p1"], W, H)[:32]
rec = reconstruct(fr, K, R, t, pin)
import pickle
pickle.dump(dict(I=I, fr=fr, s_rel=s_rel, s_fb=s_fb, inl=inl, pin=pin, first=first, X=rec["X"][rec["keep"]], sr=s_rel[pin][rec["keep"]],
                 auc_rel=fauc(fr, s_rel), auc_fb=fauc(fr, s_fb), img_snow=img_snow, clean=S["imgs"][I], K=K,
                 deg={f: degrade(S["imgs"][I], f, 1, I, K) for f in ["fog", "night", "rain", "snow", "blur", "jpeg", "glare"]},
                 gal={f: degrade(S["imgs"][820], f, 2 if f != "clean" else 0, 820, K) for f in ["clean", "fog", "night", "blur", "rain", "snow", "jpeg", "glare"]},
                 boreas={k: B[k][100] for k in B}, boreas60=B["snow"][60]), open(OUT + "/state.pkl", "wb"))
print("state saved")
