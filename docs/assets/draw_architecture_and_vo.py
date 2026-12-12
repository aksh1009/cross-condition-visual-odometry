"""Simple project-style architecture + VO trajectory figure (serif)."""
import sys, pickle, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

STATE, TRAJ, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
d = pickle.load(open(STATE, "rb")); T = pickle.load(open(TRAJ, "rb"))
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 13, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e3e3e3",
                     "axes.axisbelow": True, "savefig.facecolor": "white"})
CMAP = plt.get_cmap("RdYlGn"); fr = d["fr"]; H, W = d["clean"].shape
COL = {"GT": "#222222", "RANSAC": "#9e9e9e", "MAGSAC++": "#8e6bbf", "FB + grid": "#3b6fb6", "learned + grid (ours)": "#e07b39"}
STY = {"GT": dict(lw=2.6, ls="-"), "RANSAC": dict(lw=1.3, ls=":"), "MAGSAC++": dict(lw=1.5, ls="--"), "FB + grid": dict(lw=1.8, ls="-"),
       "learned + grid (ours)": dict(lw=1.8, ls="-")}

def traj_ax(ax, cond, legend=False, small=False):
    g = T["gt"]; ax.plot(g[:, 0], g[:, 2], color=COL["GT"], label="ground truth", **STY["GT"])
    for name in ["RANSAC", "MAGSAC++", "FB + grid", "learned + grid (ours)"]:
        r = T[(cond, name)]; ax.plot(r["pos"][:, 0], r["pos"][:, 2], color=COL[name], label=f"{name}" if small else f"{name}  (ATE {r['ate']:.1f} m)", **STY[name])
    ax.plot(g[0, 0], g[0, 2], "o", color="k", ms=6 if not small else 4); ax.set_aspect("equal", adjustable="datalim")
    if small: ax.set_xticks([]); ax.set_yticks([]); ax.grid(False); [s.set_visible(False) for s in ax.spines.values()]
    else: ax.set_xlabel("x (m)"); ax.set_ylabel("z (m)")
    if legend: ax.legend(frameon=False, fontsize=11.5, loc="best")

# ================================================================= simple architecture
FH = 3.3
fig = plt.figure(figsize=(18, FH)); A = fig.add_axes([0, 0, 1, 1]); A.set_xlim(0, 18); A.set_ylim(0, FH); A.axis("off")
n, G = 6, 0.42; Wc = (17.6 - (n - 1) * G) / n; Y, Hc = 0.15, 3.0
xs = [0.2 + i * (Wc + G) for i in range(n)]
cards = [("Camera frames", "KITTI + Boreas", "#3b6fb6"), ("Bad weather", "synthetic + real", "#3b6fb6"),
         ("Feature tracking", "FAST + KLT", "#3b6fb6"), ("Trust score", "which matches to trust", "#e07b39"),
         ("Pose estimation", "PROSAC + spatial grid", "#3b6fb6"), ("VO trajectory", "ours vs ground truth", "#4c9a52")]
fills = {"#3b6fb6": "#f3f6fb", "#e07b39": "#fdf3ea", "#4c9a52": "#eef6ee"}
for i, (t, sub, c) in enumerate(cards):
    x = xs[i]
    A.add_patch(FancyBboxPatch((x, Y), Wc, Hc, boxstyle="round,pad=0.02,rounding_size=0.18", fc=fills[c], ec=c, lw=2))
    A.add_patch(plt.Circle((x + 0.32, Y + Hc - 0.33), 0.19, color=c, zorder=5))
    A.text(x + 0.32, Y + Hc - 0.33, str(i + 1), ha="center", va="center", color="white", fontsize=13, fontweight="bold", zorder=6)
    A.text(x + Wc / 2 + 0.12, Y + Hc - 0.33, t, ha="center", va="center", fontsize=15.5, fontweight="bold", color="#1d1d1d")
    A.text(x + Wc / 2, Y + 0.3, sub, ha="center", va="center", fontsize=12.5, color="#333", style="italic")
    if i < n - 1:
        A.add_patch(FancyArrowPatch((x + Wc + 0.04, Y + Hc / 2), (xs[i + 1] - 0.04, Y + Hc / 2), arrowstyle="-|>", mutation_scale=24, lw=2.2, color="#444"))
iw = Wc - 0.3; ih = iw * H / W; iy = Y + (Hc - ih) / 2 - 0.02
def put(ax_img, x):
    ax = fig.add_axes([(x + 0.15) / 18, iy / FH, iw / 18, ih / FH]); ax.imshow(ax_img, cmap="gray", vmin=0, vmax=255)
    ax.set_xticks([]); ax.set_yticks([]); [s.set_color("#666") for s in ax.spines.values()]; return ax
cy0 = Y + Hc / 2 - 0.02
a0 = fig.add_axes([(xs[0] + 0.15) / 18, (cy0 + 0.04) / FH, iw / 18, ih / FH]); a0.imshow(d["clean"], cmap="gray"); a0.set_xticks([]); a0.set_yticks([])
a0b = fig.add_axes([(xs[0] + 0.15) / 18, (cy0 - ih - 0.04) / FH, iw / 18, ih / FH]); a0b.imshow(d["boreas60"], cmap="gray"); a0b.set_xticks([]); a0b.set_yticks([])
an = fig.add_axes([(xs[1] + 0.15) / 18, (cy0 + 0.04) / FH, iw / 18, ih / FH]); an.imshow(d["deg"]["snow"], cmap="gray", vmin=0, vmax=255); an.set_xticks([]); an.set_yticks([])
ab = fig.add_axes([(xs[1] + 0.15) / 18, (cy0 - ih - 0.04) / FH, iw / 18, ih / FH]); ab.imshow(d["boreas"]["rain"], cmap="gray", vmin=0, vmax=255); ab.set_xticks([]); ab.set_yticks([])
a2 = put(d["img_snow"], xs[2])
for (x0, y0), (x1, y1) in zip(fr["p0"][::2], fr["p1"][::2]): a2.plot([x0, x1], [y0, y1], color="#00c8ff", lw=0.7)
a2.set_xlim(0, W); a2.set_ylim(H, 0)
a3 = put(d["img_snow"], xs[3]); o = np.argsort(d["s_rel"])
a3.scatter(fr["p1"][o, 0], fr["p1"][o, 1], c=d["s_rel"][o], cmap=CMAP, vmin=0, vmax=1, s=5, edgecolors="none"); a3.set_xlim(0, W); a3.set_ylim(H, 0)
a4 = put(d["img_snow"], xs[4]); pin = d["pin"]
for gx in range(1, 8): a4.axvline(gx * W / 8, color="white", lw=0.5)
for gy in range(1, 4): a4.axhline(gy * H / 4, color="white", lw=0.5)
a4.scatter(fr["p1"][pin, 0], fr["p1"][pin, 1], s=3, color="#7CFC00", edgecolors="none"); a4.scatter(fr["p1"][~pin, 0], fr["p1"][~pin, 1], s=6, color="red", marker="x", lw=0.6)
a4.set_xlim(0, W); a4.set_ylim(H, 0)
a5 = fig.add_axes([(xs[5] + 0.3) / 18, (Y + 0.6) / FH, (Wc - 0.6) / 18, (Hc - 1.25) / FH])
g = T["gt"]; a5.plot(g[:, 0], g[:, 2], color="#222", lw=2.4); r = T[(("snow", 1), "learned + grid (ours)")]["pos"]; a5.plot(r[:, 0], r[:, 2], color="#e07b39", lw=1.8)
a5.set_aspect("equal", adjustable="datalim"); a5.set_xticks([]); a5.set_yticks([]); a5.grid(False); [q.set_visible(False) for q in a5.spines.values()]
fig.savefig(f"{OUT}/architecture_simple.png", dpi=120); plt.close(fig)

# ================================================================= trajectories
fig, axs = plt.subplots(1, 3, figsize=(18, 6.2))
for ax, (cond, lab) in zip(axs, [(("clean", 0), "(a) clean"), (("snow", 1), "(b) snow, never seen in training"), (("rain", 2), "(c) heavy rain + lens drops")]):
    traj_ax(ax, cond, legend=True)
    if cond == ("rain", 2): ax.legend(frameon=False, fontsize=11.5, loc="upper left")
    else: ax.legend(frameon=False, fontsize=11.5, loc="upper right"); ax.text(0.5, -0.14, lab, transform=ax.transAxes, ha="center", va="top", fontsize=16)
fig.subplots_adjust(left=0.05, right=0.99, top=0.97, bottom=0.17, wspace=0.22)
fig.savefig(f"{OUT}/vo_trajectories.png", dpi=110); plt.close(fig)
print("drawn")
