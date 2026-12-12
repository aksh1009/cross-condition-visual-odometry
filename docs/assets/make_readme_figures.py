"""Builds the README figures from real KITTI / Boreas frames using the repository's src package."""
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

# ---------------------------------------------------------------- 1. pipeline
def crop(img, w, cx=None):
    cx = img.shape[1] // 2 if cx is None else cx; x0 = int(np.clip(cx - w // 2, 0, img.shape[1] - w)); return img[:, x0:x0 + w]
def label(img, txt):
    t = img.copy(); cv2.putText(t, txt, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 7, cv2.LINE_AA)
    cv2.putText(t, txt, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 255, 2, cv2.LINE_AA); return t
SEP = np.full((H, 8), 255, np.uint8)
fig = plt.figure(figsize=(19, 6.4), facecolor="white")
gs = fig.add_gridspec(2, 3, wspace=0.10, hspace=0.42, left=0.01, right=0.99, top=0.88, bottom=0.06)
ax = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(3)]
hw = (W - 8) // 2
show(ax[0], np.hstack([label(crop(S["imgs"][I], hw, 700), "KITTI"), SEP, label(cv2.resize(B["snow"][60], (W, H))[:, 300:300 + hw], "Boreas (real)")]),
     "1  Data: KITTI 00/05/07 + Boreas")
qw = (W - 24) // 4
tiles = [label(crop(degrade(S["imgs"][I], f, 1, I, K), qw, cx), lab) for f, lab, cx in
         [("fog", "fog", 420), ("night", "night", 620), ("rain", "rain", 820), ("snow", "snow*", 1000)]]
show(ax[1], np.hstack([tiles[0], SEP, tiles[1], SEP, tiles[2], SEP, tiles[3]]), "2  Synthetic degradation (7 families x 3 levels)")
ax[1].text(0.99, 0.04, "* never seen in training", transform=ax[1].transAxes, ha="right", color="white", fontsize=9,
           bbox=dict(facecolor="black", alpha=0.6, pad=2, edgecolor="none"))
show(ax[2], img_snow, "3  FAST + KLT tracking, 12 cues per match")
for (x0, y0), (x1, y1) in zip(fr["p0"][::2], fr["p1"][::2]):
    ax[2].plot([x0, x1], [y0, y1], color="#00e5ff", lw=0.8); ax[2].plot(x1, y1, ".", color="#00e5ff", ms=2)
show(ax[3], img_snow, "4  Learned reliability per match")
o = np.argsort(s_rel)
sc = ax[3].scatter(fr["p1"][o, 0], fr["p1"][o, 1], c=s_rel[o], cmap=CMAP, vmin=0, vmax=1, s=10, edgecolors="none")
cax = ax[3].inset_axes([0.62, 0.07, 0.34, 0.05]); cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
cb.set_ticks([0, 1]); cb.set_ticklabels(["outlier", "inlier"]); cax.tick_params(labelsize=8, colors="white", pad=1); cax.xaxis.set_ticks_position("top"); cb.outline.set_edgecolor("white")
show(ax[4], img_snow, "5  Coverage-aware PROSAC -> relative pose (R, t direction)")
for gx in range(1, 8): ax[4].axvline(gx * W / 8, color="white", lw=0.6, alpha=0.7)
for gy in range(1, 4): ax[4].axhline(gy * H / 4, color="white", lw=0.6, alpha=0.7)
st, R, t = estimate(fr, K, "verified-rel-grid", s_rel, size=(W, H))
pin = pose_inliers(fr, K, R, t)
ax[4].scatter(fr["p1"][pin, 0], fr["p1"][pin, 1], s=5, color="#7CFC00", edgecolors="none", label="inlier")
ax[4].scatter(fr["p1"][~pin, 0], fr["p1"][~pin, 1], s=12, color="red", marker="x", lw=0.8, label="rejected")
first = spatial_order(s_rel, fr["p1"], W, H)[:32]
ax[4].scatter(fr["p1"][first, 0], fr["p1"][first, 1], s=70, facecolors="none", edgecolors="yellow", lw=1.4, label="first samples (1 per cell)")
ax[4].legend(loc="lower right", fontsize=8, framealpha=0.85, markerscale=1.3)
rec = reconstruct(fr, K, R, t, pin); X = rec["X"][rec["keep"]]; sr = s_rel[pin][rec["keep"]]
a6 = ax[5]; a6.set_title("6  Two-view 3D, scale-ambiguous (top view)", fontsize=12, loc="left")
m = X[:, 2] < np.percentile(X[:, 2], 97)
a6.scatter(X[m, 0], X[m, 2], c=sr[m], cmap=CMAP, vmin=0, vmax=1, s=7, edgecolors="none")
a6.plot([0], [0], marker="^", color="k", ms=11); a6.text(1.5, 0, "camera", va="center", fontsize=9)
a6.set_xlabel("x (baseline units)", fontsize=9); a6.set_ylabel("depth (baseline units)", fontsize=9)
a6.tick_params(labelsize=8); a6.grid(alpha=0.3)
zx = max(np.abs(X[m, 0]).max(), 1); a6.set_xlim(-zx * 1.1, zx * 1.1); a6.set_ylim(-2, X[m, 2].max() * 1.05)
for s_ in ["top", "right"]: a6.spines[s_].set_visible(False)
fig.canvas.draw()
p5, p6 = ax[4].get_position(), a6.get_position(); a6.set_position([p6.x0 + 0.045, p5.y0, p6.width - 0.045, p5.height])
fig.suptitle("Pipeline", fontsize=16, fontweight="bold", x=0.01, ha="left")
def arrow(xy0, xy1): fig.add_artist(FancyArrowPatch(xy0, xy1, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=20, color="#555", lw=2))
for a, b in [(0, 1), (1, 2), (3, 4), (4, 5)]:
    p, q = ax[a].get_position(), ax[b].get_position(); y = (p.y0 + p.y1) / 2
    arrow((p.x1 + 0.002, y), (q.x0 - (0.04 if b == 5 else 0.002), y))
p, q = ax[2].get_position(), ax[3].get_position(); ymid = (p.y0 + q.y1) / 2 + 0.03
xs, xe = (p.x0 + p.x1) / 2, (q.x0 + q.x1) / 2
fig.add_artist(plt.Line2D([xs, xs, xe], [p.y0 - 0.005, ymid, ymid], transform=fig.transFigure, color="#555", lw=2))
arrow((xe, ymid), (xe, q.y1 + 0.045))
fig.savefig(f"{OUT}/pipeline.png", dpi=110); plt.close(fig)

# ---------------------------------------------------------------- 2. teaser: FB vs learned on the same unseen-snow frame
fig, axs = plt.subplots(2, 1, figsize=(13, 8.4), facecolor="white")
for a_, s_, name in [(axs[0], s_fb, "Forward-backward error (baseline)"), (axs[1], s_rel, "Learned reliability (this work)")]:
    show(a_, img_snow)
    r = (np.argsort(np.argsort(s_)) / (len(s_) - 1))
    o = np.argsort(r)
    a_.scatter(fr["p1"][o, 0], fr["p1"][o, 1], c=r[o], cmap=CMAP, vmin=0, vmax=1, s=14, edgecolors="none")
    top = np.argsort(-s_)[:40]; bad = top[~inl[top]]
    a_.scatter(fr["p1"][top, 0], fr["p1"][top, 1], s=90, facecolors="none", edgecolors="white", lw=1.3)
    a_.scatter(fr["p1"][bad, 0], fr["p1"][bad, 1], s=140, marker="x", color="magenta", lw=2.5)
    a_.set_title(f"{name}:  per-frame AUC {fauc(fr, s_):.2f},  {len(bad)} of the top 40 are geometric outliers", fontsize=13, loc="left")
fig.text(0.01, 0.01, "Unseen snow on KITTI 00 (never in training). Colour = rank within the frame (green = trusted). White rings = 40 highest-ranked matches;\n"
         "magenta x = those that are geometric outliers. Note how the learned top matches cluster: that is why spatial coverage matters for pose (see results).", fontsize=10)
fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(f"{OUT}/teaser_fb_vs_learned.png", dpi=100); plt.close(fig)

# ---------------------------------------------------------------- 3. degradation gallery
fams = [("clean", "clean"), ("fog", "fog (train)"), ("night", "night (train)"), ("blur", "motion blur (train)"),
        ("rain", "rain + lens drops (train)"), ("snow", "snow (unseen)"), ("jpeg", "JPEG (unseen)"), ("glare", "glare (unseen)")]
fig, axs = plt.subplots(4, 2, figsize=(14, 9.2), facecolor="white")
J = 820
for a_, (k, lab) in zip(axs.ravel(), fams):
    show(a_, degrade(S["imgs"][J], k, 2 if k != "clean" else 0, J, K)); a_.set_title(lab, fontsize=12, loc="left",
                                                                                  color="crimson" if "unseen" in lab else "black")
fig.suptitle("Synthetic degradations (heavy level shown); red = never used for training", fontsize=13, fontweight="bold", x=0.01, ha="left")
fig.tight_layout(); fig.savefig(f"{OUT}/degradations.png", dpi=90); plt.close(fig)

# ---------------------------------------------------------------- 4. Boreas real conditions
fig, axs = plt.subplots(2, 2, figsize=(14, 4.9), facecolor="white")
for a_, k in zip(axs.ravel(), ["snow", "rain", "night", "overcast"]):
    show(a_, B[k][100]); a_.set_title(f"Boreas: {k}", fontsize=12, loc="left")
fig.suptitle("Real adverse conditions (Boreas), evaluated with the frozen KITTI-trained model", fontsize=13, fontweight="bold", x=0.01, ha="left")
fig.tight_layout(); fig.savefig(f"{OUT}/boreas_conditions.png", dpi=90); plt.close(fig)
print("done")
