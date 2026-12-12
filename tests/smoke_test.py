"""Smoke test for src/: track 60 KITTI 00 frames, train a tiny reliability model, estimate poses and triangulate.
Run from the repository root:  KITTI_ROOT=./data/kitti python -m tests.smoke_test   (downloads ~60 frames if missing)."""
import numpy as np
from src import data_loader as dl
from src.feature_tracker import collect, to_table, CUES
from src.reliability_model import train_classifier, predict_reliability
from src.pose_estimation import estimate, angle_deg
from src.reconstruction import pose_inliers, reconstruct
from src.evaluation import per_frame_auc

dl.fetch_sequence("00", 60); S = dl.load_sequence("00", 60)
train_fr, test_fr = collect(S, "rain", 1, 0, 30), collect(S, "snow", 1, 30, 60)
model = train_classifier(to_table(train_fr, "rain-medium"))
tt = to_table(test_fr, "snow-medium")
auc_l, n = per_frame_auc(tt, predict_reliability(model, tt[CUES].values)); auc_fb, _ = per_frame_auc(tt, -tt.fb_err.values)
print(f"per-frame AUC on {n} evaluable frames: learned {auc_l:.3f}, FB {auc_fb:.3f}")
ok = 0
for fr in test_fr:
    if fr["starved"]: continue
    st, R, t = estimate(fr, S["K"], "verified-rel-grid", predict_reliability(model, fr["cues"]), size=S["imgs"][0].shape[::-1])
    if st != "valid": continue
    rec = reconstruct(fr, S["K"], R, t, pose_inliers(fr, S["K"], R, t)); ok += 1
    tg = fr["Tgt"][:3, 3] / np.linalg.norm(fr["Tgt"][:3, 3])
    if ok == 1: print(f"frame {fr['i']}: rot err {angle_deg(fr['Tgt'][:3, :3].T @ R):.3f} deg, dir err {np.degrees(np.arccos(np.clip(t @ tg, -1, 1))):.2f} deg, {rec['n_final']} points")
assert ok > 20, "too few valid poses"
print(f"smoke test passed: {ok} valid poses")
