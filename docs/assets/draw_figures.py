"""Paper-style README figures (serif / STIX), drawn from cached inputs and the result tables."""
import sys, pickle, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

STATE, RES, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
d = pickle.load(open(STATE, "rb"))
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 13, "axes.titlesize": 14, "axes.labelsize": 14, "xtick.labelsize": 12.5, "ytick.labelsize": 12.5, "legend.fontsize": 13,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#333", "axes.linewidth": 1.0,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e3e3e3", "grid.linewidth": 0.9, "axes.axisbelow": True,
    "xtick.direction": "out", "ytick.direction": "out", "savefig.facecolor": "white", "figure.facecolor": "white"})
BLUE, ORANGE, GREEN, RED, GREY = "#3b6fb6", "#e07b39", "#4c9a52", "#c0392b", "#7f7f7f"
CMAP = plt.get_cmap("RdYlGn")
fr = d["fr"]; H, W = d["clean"].shape

def subcap(ax, txt, y=-0.16): ax.text(0.5, y, txt, transform=ax.transAxes, ha="center", va="top", fontsize=16)
def img_ax(ax, img):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(0.6); s.set_color("#555")

# ===================================================================== architecture
fig = plt.figure(figsize=(18, 7.4)); A = fig.add_axes([0, 0, 1, 1]); A.set_xlim(0, 18); A.set_ylim(0, 7.4); A.axis("off")
def box(x, y, w, h, title, fc="#f4f7fb", ec="#3b6fb6", dashed=False, tcol="#1f3b63"):
    A.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.6, ls="--" if dashed else "-"))
    A.text(x + w / 2, y + h - 0.2, title, ha="center", va="top", fontsize=15.5, fontweight="bold", color=tcol)
def thumb(img, x, y, w, cmap="gray"):
    h = w * img.shape[0] / img.shape[1]; A.imshow(img, cmap=cmap, vmin=0, vmax=255, extent=(x, x + w, y, y + h), zorder=3)
    A.add_patch(Rectangle((x, y), w, h, fill=False, lw=0.6, ec="#444", zorder=4)); return h
def arrow(p, q, rad=0.0, col="#333", lw=1.8, ls="-"):
    A.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=18, lw=lw, color=col, ls=ls, connectionstyle=f"arc3,rad={rad}", zorder=5))
def txt(x, y, s, **kw): A.text(x, y, s, **{"ha": "center", "va": "top", "fontsize": 13, "zorder": 6, **kw})

Y, Hb, G = 3.3, 3.45, 0.32
Wb = (17.6 - 5 * G) / 6
xs = [0.2 + i * (Wb + G) for i in range(6)]
TOP = Y + Hb - 0.72                        # top of content area
# (1) input
box(xs[0], Y, Wb, Hb, "Input stream")
tw0 = Wb - 0.3; h = tw0 * H / W
thumb(d["clean"], xs[0] + 0.15, TOP - h, tw0); thumb(d["boreas60"], xs[0] + 0.15, TOP - 2 * h - 0.15, tw0)
txt(xs[0] + Wb / 2, TOP - 2 * h - 0.32, "KITTI 00 / 05 / 07\nBoreas (real conditions)", fontsize=12.5)
# (2) degradation
box(xs[1], Y, Wb, Hb, r"Degradation $\mathcal{D}_{k,\ell}$")
tw = (Wb - 0.4) / 2; crop_w = int(W * 0.62); th = tw * H / crop_w
for j, f in enumerate(["fog", "night", "rain", "snow"]):
    cx = xs[1] + 0.15 + (j % 2) * (tw + 0.1); cy = TOP - th - (j // 2) * (th + 0.42)
    thumb(d["deg"][f][:, 250:250 + crop_w], cx, cy, tw)
    A.text(cx + tw / 2, cy - 0.05, f + ("$^{*}$" if f == "snow" else ""), ha="center", va="top", fontsize=12)
txt(xs[1] + Wb / 2, TOP - 2 * th - 0.42 - 0.45, "7 families × 3 levels\n$^{*}$snow, JPEG, glare: never trained on", fontsize=12)
# (3) tracker
box(xs[2], Y, Wb, Hb, "FAST + KLT tracking")
x0, w0 = xs[2] + 0.15, Wb - 0.3; h0 = w0 * H / W; y0 = TOP - h0 - 0.1
thumb(d["img_snow"], x0, y0, w0); sx, sy = w0 / W, h0 / H
for (a1, b1), (a2, b2) in zip(fr["p0"][::3], fr["p1"][::3]):
    A.plot([x0 + a1 * sx, x0 + a2 * sx], [y0 + h0 - b1 * sy, y0 + h0 - b2 * sy], color="#00c8ff", lw=0.6, zorder=4)
txt(xs[2] + Wb / 2, y0 - 0.25, r"tracks $\mathbf{u}_i \rightarrow \mathbf{u}^{\prime}_i$" + "\nforward-backward gate (2 px)\nfresh tracker per block", fontsize=12.5, linespacing=1.4)
# (4) cues
box(xs[3], Y, Wb, Hb, r"Per-match cues $\mathbf{x}_i$")
rows = [("tracking", "FB error, LK residual"), ("texture", "min-eigenvalue, local std, gradient"), ("motion", "flow magnitude, flow deviation"),
        ("position", "row, column, density"), ("history", "track age")]
for k, (g, c) in enumerate(rows):
    yy = TOP - k * 0.46
    A.text(xs[3] + 0.2, yy, g, fontsize=12.5, fontweight="bold", va="top", color="#1f3b63")
    A.text(xs[3] + 0.2, yy - 0.22, c, fontsize=11.5, va="top")
txt(xs[3] + Wb / 2, Y + 0.38, r"$\mathbf{x}_i \in \mathbb{R}^{12}$ (local cues only)", fontsize=12.5)
# (5) model
box(xs[4], Y, Wb, Hb, r"Reliability model $f_\theta$", fc="#fdf3ea", ec=ORANGE, tcol="#7a3d12")
for k_ in range(3):
    bx = xs[4] + Wb / 2 - 0.7 + k_ * 0.7; by = TOP - 0.42
    pts = [(bx, by + 0.3), (bx - 0.17, by + 0.06), (bx + 0.17, by + 0.06), (bx - 0.27, by - 0.18), (bx - 0.07, by - 0.18)]
    for (p1, p2) in [(0, 1), (0, 2), (1, 3), (1, 4)]: A.plot([pts[p1][0], pts[p2][0]], [pts[p1][1], pts[p2][1]], color="#7a3d12", lw=1, zorder=5)
    A.scatter(*zip(*pts), s=14, color=ORANGE, zorder=6, edgecolors="#7a3d12", linewidths=0.6)
    if k_ < 2: A.text(bx + 0.35, by + 0.03, "+", fontsize=13, ha="center", va="center", color="#7a3d12")
x0, w0 = xs[4] + 0.15, Wb - 0.3; h0 = w0 * H / W; y0 = TOP - 0.95 - h0
thumb(d["img_snow"], x0, y0, w0); o = np.argsort(d["s_rel"]); sx, sy = w0 / W, h0 / H
A.scatter(x0 + fr["p1"][o, 0] * sx, y0 + h0 - fr["p1"][o, 1] * sy, c=d["s_rel"][o], cmap=CMAP, vmin=0, vmax=1, s=2.4, zorder=5, edgecolors="none")
txt(xs[4] + Wb / 2, y0 - 0.25, r"$p_i = f_\theta(\mathbf{x}_i) \approx P(\mathrm{inlier}\mid\mathbf{x}_i)$" + "\ngradient-boosted trees", fontsize=12.5, linespacing=1.4)
# (6) estimation
box(xs[5], Y, Wb, Hb, "Robust estimation")
steps = ["order matches by $p_i$ (PROSAC)", "one sample per cell (8×4 grid)", "verify against MAGSAC++", r"$\mathbf{E} \;\rightarrow\; (\mathbf{R}, \hat{\mathbf{t}})$"]
sh, sg = 0.46, 0.22
for k, s_ in enumerate(steps):
    yt = TOP - k * (sh + sg)
    A.add_patch(FancyBboxPatch((xs[5] + 0.18, yt - sh), Wb - 0.36, sh, boxstyle="round,pad=0.01,rounding_size=0.06", fc="white", ec="#9bb2d6", lw=1, zorder=4))
    A.text(xs[5] + Wb / 2, yt - sh / 2, s_, ha="center", va="center", fontsize=11.8, zorder=5)
    if k < 3: arrow((xs[5] + Wb / 2, yt - sh - 0.01), (xs[5] + Wb / 2, yt - sh - sg + 0.01), lw=1.1)
for i in range(5): arrow((xs[i] + Wb + 0.02, Y + Hb / 2), (xs[i + 1] - 0.02, Y + Hb / 2))
A.text(9.0, 7.27, "Cross-condition correspondence reliability for monocular visual odometry", ha="center", va="top", fontsize=18, fontweight="bold")

BY, BH = 0.9, 1.75
# evaluation
ex, ew = xs[0], xs[1] + Wb - xs[0]
box(ex, BY, ew, BH, "Evaluation (frozen model)", fc="#f7f7f7", ec=GREY, tcol="#444")
A.text(ex + 0.25, BY + BH - 0.6, "unseen families: snow, JPEG, glare\nKITTI 05: external sequence", ha="left", va="top", fontsize=12.3, linespacing=1.45)
A.text(ex + ew / 2 + 0.15, BY + BH - 0.6, "KITTI 07: untouched confirmation\nBoreas: snow / rain / night / overcast", ha="left", va="top", fontsize=12.3, linespacing=1.45)
# supervision
sx0, sw = xs[2], xs[4] + Wb - xs[2]
box(sx0, BY, sw, BH, "Supervision (training only)", fc="#f7f7f7", ec=GREY, dashed=True, tcol="#444")
A.text(sx0 + sw / 2, BY + BH - 0.78, r"GT pose $(\mathbf{R}^{gt}, \mathbf{t}^{gt})$  $\rightarrow$  $\mathbf{E}^{gt}$  $\rightarrow$  Sampson distance $d_i$  $\rightarrow$  $y_i = [\,d_i < 1\,\mathrm{px}\,]$",
       ha="center", va="center", fontsize=13.5)
A.text(sx0 + sw / 2, BY + 0.38, "KITTI 00 frames 0–499 · clean + fog / night / blur / rain · leave-one-family-out", ha="center", va="center", fontsize=12, color="#333")
arrow((xs[4] + Wb / 2, BY + BH + 0.02), (xs[4] + Wb / 2, Y - 0.02), col=GREY, ls="--")
# outputs
ox = xs[5]
box(ox, BY, Wb, BH, "Outputs", fc="#eef6ee", ec=GREEN, tcol="#245c29")
A.text(ox + Wb / 2, BY + BH - 0.6, r"relative pose $(\mathbf{R}, \hat{\mathbf{t}})$, no metric scale" + "\ntwo-view 3D points, up to scale", ha="center", va="top", fontsize=12.2, linespacing=1.5)
arrow((ox + Wb / 2, Y - 0.02), (ox + Wb / 2, BY + BH + 0.02))
A.text(9.0, 0.45, "Metrics: per-frame ROC-AUC  ·  accurate / catastrophic frame rate (rotation and translation-direction error)  ·  3D contamination", ha="center",
       va="center", fontsize=13, color="#333", style="italic")
fig.savefig(f"{OUT}/architecture_detailed.png", dpi=120); plt.close(fig)

# ===================================================================== teaser
fig, axs = plt.subplots(1, 2, figsize=(18, 3.45))
for a_, s_, name in [(axs[0], d["s_fb"], "Forward-backward error (baseline)"), (axs[1], d["s_rel"], "Learned reliability (ours)")]:
    img_ax(a_, d["img_snow"]); r = np.argsort(np.argsort(s_)) / (len(s_) - 1); o = np.argsort(r)
    a_.scatter(fr["p1"][o, 0], fr["p1"][o, 1], c=r[o], cmap=CMAP, vmin=0, vmax=1, s=9, edgecolors="none")
    top = np.argsort(-s_)[:40]; bad = top[~d["inl"][top]]
    a_.scatter(fr["p1"][top, 0], fr["p1"][top, 1], s=70, facecolors="none", edgecolors="white", lw=1.2)
    a_.scatter(fr["p1"][bad, 0], fr["p1"][bad, 1], s=120, marker="x", color="magenta", lw=2.4)
    auc = d["auc_fb"] if s_ is d["s_fb"] else d["auc_rel"]
    subcap(a_, f"({'a' if a_ is axs[0] else 'b'}) {name}: AUC {auc:.2f}, {len(bad)}/40 top matches are outliers", y=-0.05)
fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.11, wspace=0.03)
fig.savefig(f"{OUT}/teaser_fb_vs_learned.png", dpi=110); plt.close(fig)

# ===================================================================== data: degradations + Boreas
fig = plt.figure(figsize=(18, 5.0))
gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.03, left=0.005, right=0.995, top=0.995, bottom=0.06)
labs = [("clean", "clean"), ("fog", "fog"), ("night", "night"), ("blur", "motion blur"), ("rain", "rain + lens drops"),
        ("snow", r"snow$^{*}$"), ("jpeg", r"JPEG$^{*}$"), ("glare", r"glare$^{*}$")]
for k, (key, lab) in enumerate(labs):
    a_ = fig.add_subplot(gs[k // 4, k % 4]); img_ax(a_, d["gal"][key]); subcap(a_, lab, y=-0.04)
for k, c in enumerate(["snow", "rain", "night", "overcast"]):
    a_ = fig.add_subplot(gs[2, k]); img_ax(a_, d["boreas"][c]); subcap(a_, f"Boreas {c} (real)", y=-0.04)
fig.savefig(f"{OUT}/data_conditions.png", dpi=95); plt.close(fig)

# ===================================================================== results 1: reliability + pose
auc = pd.read_csv(f"{RES}/auc_local_vs_fb_ci.csv")
names = {"KITTI 00, held-out training family": "held-out\nfamily", "KITTI 00, unseen family": "unseen\nfamily",
         "KITTI 05, external sequence": "KITTI 05", "KITTI 07, untouched sequence": "KITTI 07", "Boreas snow": "Boreas\nsnow",
         "Boreas rain": "Boreas\nrain", "Boreas overcast": "Boreas\novercast", "Boreas night": "Boreas\nnight"}
auc = auc.set_index("evaluation").loc[list(names)]
pose = pd.read_csv(f"{RES}/pose_summary_all_datasets.csv")
meth = [("RANSAC", "RANSAC"), ("MAGSAC++", "MAGSAC++"), ("verified-random-grid", "random\n+ grid"), ("verified-fb-grid", "FB\n+ grid"), ("verified-rel-grid", "learned\n+ grid")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(18, 5.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
x = np.arange(len(auc)); w = 0.38
a1.bar(x - w / 2, auc.fb, w, color=BLUE, ec="#222", lw=0.8, label="FB error")
a1.bar(x + w / 2, auc.local, w, color=ORANGE, ec="#222", lw=0.8, hatch="///", label="learned (ours)")
for i, (f_, l_) in enumerate(zip(auc.fb, auc.local)):
    a1.text(i - w / 2, f_ + 0.006, f"{f_:.2f}", ha="center", va="bottom", fontsize=11.5)
    a1.text(i + w / 2, l_ + 0.006, f"{l_:.2f}", ha="center", va="bottom", fontsize=11.5)
a1.set_xticks(x); a1.set_xticklabels(list(names.values())); a1.set_ylim(0.6, 0.97); a1.set_ylabel("per-frame ROC-AUC")
a1.axvline(3.5, color="#999", lw=1, ls=":"); a1.text(1.5, 0.96, "KITTI (synthetic)", ha="center", fontsize=13, style="italic")
a1.text(5.5, 0.96, "Boreas (real, frozen model)", ha="center", fontsize=13, style="italic")
a1.legend(loc="upper left", bbox_to_anchor=(0.0, 0.95), frameon=False, ncol=2)
subcap(a1, "(a) Correspondence reliability (per-frame AUC)", y=-0.2)
xs_ = np.arange(len(meth)); dsets = [("KITTI 00 test", "KITTI 00", BLUE, "o"), ("KITTI 05 external", "KITTI 05", ORANGE, "s"), ("KITTI 07 confirmation", "KITTI 07", GREEN, "^")]
for j, (ds, lab, col, mk) in enumerate(dsets):
    v = [100 * pose[(pose.method == m) & (pose.dataset == ds)].accurate_rate.iloc[0] for m, _ in meth]
    a2.plot(xs_ + (j - 1) * 0.08, v, marker=mk, color=col, lw=1.8, ms=8, label=lab)
a2.set_xticks(xs_); a2.set_xticklabels([l for _, l in meth]); a2.set_ylabel("accurate frames (%)"); a2.set_ylim(70, 92)
a2.annotate("learned ≈ FB\n(KITTI 07: −0.27 pts,\n95% CI [−0.78, +0.24])", xy=(3.5, 89.5), xytext=(2.2, 74.5), fontsize=12,
            arrowprops=dict(arrowstyle="->", color="#444", lw=1))
a2.legend(loc="upper left", frameon=False)
subcap(a2, "(b) Relative pose (rot. < 0.5°, dir. < 5°)", y=-0.2)
fig.subplots_adjust(left=0.05, right=0.99, top=0.96, bottom=0.24, wspace=0.18)
fig.savefig(f"{OUT}/results_reliability_pose.png", dpi=110); plt.close(fig)

# ===================================================================== results 2: reconstruction
dec = pd.read_csv(f"{RES}/reconstruction_by_reliability_decile.csv")
fig, (b1, b2) = plt.subplots(1, 2, figsize=(18, 5.0))
b1.bar(dec.decile, 100 * dec.contamination, color=[CMAP(v) for v in np.linspace(0.05, 0.95, 10)], ec="#222", lw=0.8)
for xx, v in zip(dec.decile, 100 * dec.contamination): b1.text(xx, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=11.5)
b1.set_xticks(dec.decile); b1.set_xlabel("predicted-reliability decile within the frame (10 = most reliable)"); b1.set_ylabel("points from outlier matches (%)")
subcap(b1, "(a) Reliability flags geometrically inconsistent 3D points", y=-0.22)
b2.plot(dec.decile, dec.median_reproj_px, "o-", color=BLUE, lw=1.8, ms=7, label="median reprojection error (px)")
b2.set_ylabel("reprojection error (px)"); b2.set_xticks(dec.decile); b2.set_xlabel("predicted-reliability decile within the frame")
b3 = b2.twinx(); b3.plot(dec.decile, 100 * dec.median_depth_err, "s--", color=ORANGE, lw=1.8, ms=7, label="median rel. depth error (%)")
b3.set_ylim(0, 2); b3.set_ylabel("relative depth error (%)"); b3.grid(False); b3.spines["right"].set_visible(True)
h1, l1 = b2.get_legend_handles_labels(); h2, l2 = b3.get_legend_handles_labels(); b2.legend(h1 + h2, l1 + l2, frameon=False, loc="upper right")
subcap(b2, "(b) ...but not more precise depth (scale-aligned, two-view)", y=-0.22)
fig.subplots_adjust(left=0.05, right=0.95, top=0.96, bottom=0.25, wspace=0.25)
fig.savefig(f"{OUT}/results_reconstruction.png", dpi=110); plt.close(fig)
print("drawn")
