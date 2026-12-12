"""Poster-style architecture diagram (serif)."""
import sys, pickle, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon

STATE, TRAJ, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
d = pickle.load(open(STATE, "rb")); T = pickle.load(open(TRAJ, "rb"))
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "savefig.facecolor": "white"})
CMAP = plt.get_cmap("RdYlGn"); fr = d["fr"]; H, W = d["clean"].shape
NAVY, NAVY2, BLUE, GREYP, EDGE = "#1c2b45", "#243a5e", "#2f5d9b", "#d9dde3", "#3a3a3a"
FW, FH = 18, 10.2
fig = plt.figure(figsize=(FW, FH)); A = fig.add_axes([0, 0, 1, 1]); A.set_xlim(0, FW); A.set_ylim(0, FH); A.axis("off")

def rbox(x, y, w, h, fc, ec=EDGE, lw=1.6, r=0.12, z=1):
    A.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))
def T_(x, y, s, size=14, color="#111", weight="normal", ha="center", va="center", z=10, style="normal"):
    A.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, zorder=z, style=style)
def img(im, x, y, w, h=None, z=5):
    h = w * im.shape[0] / im.shape[1] if h is None else h
    A.imshow(im, cmap="gray", vmin=0, vmax=255, extent=(x, x + w, y, y + h), aspect="auto", zorder=z)
    A.add_patch(plt.Rectangle((x, y), w, h, fill=False, ec="#222", lw=0.8, zorder=z + 1)); return h
def arrow(pts, z=8, lw=2.4):
    for p, q in zip(pts[:-2], pts[1:-1]): A.plot([p[0], q[0]], [p[1], q[1]], color=EDGE, lw=lw, zorder=z, solid_capstyle="butt")
    A.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=24, lw=lw, color=EDGE, zorder=z, shrinkA=0, shrinkB=0))

# background panel + title
rbox(0.2, 0.2, FW - 0.4, FH - 0.4, "#eef0f3", ec="#c9ced6", lw=1.2, r=0.35, z=0)
T_(FW / 2, FH - 0.62, "CROSS-CONDITION VISUAL ODOMETRY", 30, weight="bold")
T_(FW / 2, FH - 1.17, "Learning which feature matches to trust when the weather turns bad", 19, color="#333")

# ---------------- inputs column
ix, iw = 0.55, 3.0
T_(ix + iw / 2, 8.45, "Inputs", 18, weight="bold")
iwi = iw - 0.36; ihi = iwi * H / W
rbox(ix, 5.3, iw, 2.85, "white", lw=1.8); T_(ix + iw / 2, 7.85, "Camera Frames", 16)
img(d["clean"], ix + 0.18, 6.75, iwi); img(d["boreas"]["overcast"], ix + 0.18, 6.75 - ihi - 0.12, iwi, h=ihi)
T_(ix + iw / 2, 5.52, "KITTI  ·  Boreas", 12, color="#444", style="italic")
rbox(ix, 1.45, iw, 3.5, "white", lw=1.8); T_(ix + iw / 2, 4.65, "Bad Weather", 16)
img(d["deg"]["snow"], ix + 0.18, 3.5, iwi); T_(ix + iw / 2, 3.33, "synthetic: fog, night, rain, snow…", 12, color="#444", style="italic")
img(d["boreas"]["rain"], ix + 0.18, 2.1, iwi, h=ihi); T_(ix + iw / 2, 1.88, "real: Boreas snow, rain, night", 12, color="#444", style="italic")

# ---------------- top group: tracking + trust score
gx, gy, gw, gh = 4.45, 5.3, 12.3, 3.05
rbox(gx, gy, gw, gh, "white", lw=2.2, r=0.08)
rbox(gx + 3.0, gy + gh - 0.28, gw - 6.0, 0.56, NAVY, ec=NAVY, r=0.05, z=3)
T_(gx + gw / 2, gy + gh, "FEATURE TRACKING  &  LEARNED RELIABILITY", 16.5, color="white", weight="bold")
pw = (gw - 0.75) / 2
for k, (title, sub) in enumerate([("KLT FEATURE TRACKING", "FAST corners · forward-backward check"),
                                   ("LEARNED TRUST SCORE", "12 local cues · gradient-boosted trees")]):
    px = gx + 0.25 + k * (pw + 0.25)
    rbox(px, gy + 0.22, pw, gh - 0.72, NAVY2, ec=NAVY, r=0.05, z=2)
    T_(px + pw / 2, gy + gh - 0.78, title, 16.5, color="white", weight="bold")
    T_(px + pw / 2, gy + gh - 1.13, sub, 13.5, color="#dfe6f2")
    iw2 = pw - 1.5; ih2 = iw2 * H / W; ix2, iy2 = px + 0.75, gy + 0.38
    img(d["img_snow"], ix2, iy2, iw2)
    sx, sy = iw2 / W, ih2 / H
    if k == 0:
        for (a1, b1), (a2, b2) in zip(fr["p0"][::2], fr["p1"][::2]):
            A.plot([ix2 + a1 * sx, ix2 + a2 * sx], [iy2 + ih2 - b1 * sy, iy2 + ih2 - b2 * sy], color="#00d0ff", lw=0.8, zorder=7)
    else:
        o = np.argsort(d["s_rel"])
        A.scatter(ix2 + fr["p1"][o, 0] * sx, iy2 + ih2 - fr["p1"][o, 1] * sy, c=d["s_rel"][o], cmap=CMAP, vmin=0, vmax=1, s=6, zorder=7, edgecolors="none")
        T_(px + pw - 0.25, iy2 + ih2 - 0.15, "", 1)
A.add_patch(FancyArrowPatch((gx + 0.25 + pw + 0.02, gy + 1.25), (gx + 0.25 + pw + 0.23, gy + 1.25), arrowstyle="-|>", mutation_scale=16, color="white", lw=2, zorder=9))

# ---------------- bottom row
by, bh = 1.45, 3.35
# pose estimation box
p1x, p1w = 4.45, 3.6
rbox(p1x, by, p1w, bh, "white", lw=1.8); T_(p1x + p1w / 2, by + bh - 0.38, "Robust Pose Estimation", 16.5, weight="bold")
for k, s in enumerate(["Score-ordered PROSAC", "8×4 Coverage Grid", "MAGSAC++ Verification", r"Essential Matrix $\rightarrow$ R, t"]):
    yy = by + bh - 1.15 - k * 0.6
    rbox(p1x + 0.3, yy - 0.22, p1w - 0.6, 0.47, GREYP, ec="#7d838c", lw=1.1, r=0.04, z=3); T_(p1x + p1w / 2, yy + 0.02, s, 13.5)
# VO trajectory box
p2x, p2w = 8.45, 4.2
rbox(p2x, by, p2w, bh, "white", lw=1.8); T_(p2x + p2w / 2, by + bh - 0.38, "Visual Odometry Trajectory", 16.5, weight="bold")
ax = fig.add_axes([(p2x + 0.6) / FW, (by + 0.5) / FH, (p2w - 0.85) / FW, (bh - 1.45) / FH])
g = T["gt"]; r = T[(("snow", 1), "learned + grid (ours)")]["pos"]; m = T[(("snow", 1), "MAGSAC++")]["pos"]
ax.plot(g[:, 0], g[:, 2], "--", color="#2e7d32", lw=2, label="Ground Truth"); ax.plot(r[:, 0], r[:, 2], "-", color="#e07b39", lw=2, label="Ours")
ax.plot(m[:, 0], m[:, 2], ":", color="#8e6bbf", lw=1.6, label="MAGSAC++")
ax.legend(fontsize=10.5, loc="upper right", frameon=True); ax.tick_params(labelsize=9.5); ax.grid(alpha=0.3)
ax.set_xlabel("x (m)", fontsize=10); ax.set_ylabel("z (m)", fontsize=10); ax.xaxis.set_label_coords(0.5, -0.14)
T_(p2x + p2w / 2, by + bh - 0.72, "KITTI 07 · snow never seen in training", 11.5, color="#555", style="italic")
# outputs box
p3x, p3w = 13.05, 3.7
rbox(p3x, by, p3w, bh, "#e8f0fa", ec=BLUE, lw=2.2); T_(p3x + p3w / 2, by + bh - 0.38, "What It Tells You", 16.5, weight="bold")
for k, s in enumerate(["Trust score per match", "Camera motion (R, t)", "Two-view 3D points"]):
    yy = by + bh - 1.15 - k * 0.6
    rbox(p3x + 0.3, yy - 0.22, p3w - 0.6, 0.47, GREYP, ec="#7d838c", lw=1.1, r=0.04, z=3); T_(p3x + p3w / 2, yy + 0.02, s, 13.5)
T_(p3x + p3w / 2, by + 0.35, "no metric scale (monocular)", 11.5, color="#555", style="italic")

# ---------------- arrows
arrow([(ix + iw, 6.85), (gx - 0.05, 6.85)])                                   # camera -> group
arrow([(ix + iw, 3.2), (4.0, 3.2), (4.0, 6.3), (gx - 0.05, 6.3)])          # weather -> group
arrow([(gx + gw, gy + gh / 2), (gx + gw + 0.3, gy + gh / 2), (gx + gw + 0.3, 5.07), (p1x + p1w / 2, 5.07), (p1x + p1w / 2, by + bh + 0.02)])
arrow([(p1x + p1w, by + bh / 2), (p2x - 0.02, by + bh / 2)])
arrow([(p2x + p2w, by + bh / 2), (p3x - 0.02, by + bh / 2)])

# footer
A.text(FW / 2, 0.78, r"$\bf{KITTI\ +\ Boreas}$  |  trust score vs. forward-backward error: per-frame AUC 0.86 vs 0.79 (KITTI 07), 0.91 vs 0.84 (real snow)",
       fontsize=16, ha="center", va="center", zorder=10)
fig.savefig(f"{OUT}/architecture.png", dpi=120); plt.close(fig); print("drawn")
