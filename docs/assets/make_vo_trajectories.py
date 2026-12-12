"""VO trajectories on KITTI 07 (0-249): chain per-frame relative poses. Scale per step from GT (monocular VO has no scale);
rotation and translation direction come from each estimator. Failed frames repeat the previous motion."""
import os, sys, pickle, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); os.environ.setdefault("KITTI_ROOT", "./data/kitti")
from src import data_loader as dl
from src.degradations import TRAIN_FAMILIES
from src.feature_tracker import collect, to_table
from src.reliability_model import train_classifier, predict_reliability
from src.pose_estimation import estimate

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
S0 = dl.load_sequence("00", 150)
tabs = [to_table(collect(S0, f, lv, 0, 150), f"{f}-{lv}") for f in TRAIN_FAMILIES for lv in (0, 1, 2)] + [to_table(collect(S0, "clean", 0, 0, 150), "clean")]
model = train_classifier(pd.concat(tabs, ignore_index=True)); print("model trained")
S = dl.load_sequence("07", 250); K = S["K"]; H, W = S["imgs"][0].shape
METHODS = {"RANSAC": "RANSAC", "MAGSAC++": "MAGSAC++", "FB + grid": "verified-fb-grid", "learned + grid (ours)": "verified-rel-grid"}
res = {"gt": S["GT"][:, :3, 3]}
for cond in [("clean", 0), ("snow", 1), ("rain", 2)]:
    frames = collect(S, cond[0], cond[1], 0, 250)
    for name, m in METHODS.items():
        Tw = np.eye(4); pos = [Tw[:3, 3].copy()]; last = np.eye(4); nfail = 0
        for fr in frames:
            i = fr["i"]; step = np.linalg.norm(fr["Tgt"][:3, 3])
            sc = predict_reliability(model, fr["cues"]) if "rel" in m and len(fr["cues"]) else (-fr["cues"][:, 0] if len(fr["cues"]) else None)
            st, R, t = estimate(fr, K, m, sc, size=(W, H))
            if st == "valid":
                T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t / np.linalg.norm(t) * step; last = T
            else:
                T = last; nfail += 1
            Tw = Tw @ np.linalg.inv(T)            # T maps frame i-1 coords to frame i
            pos.append(Tw[:3, 3].copy())
        P = np.array(pos); G = res["gt"][:len(P)]
        ate = np.sqrt(np.mean(np.sum((P - G) ** 2, axis=1)))
        res[(cond, name)] = dict(pos=P, ate=ate, fail=nfail)
        print(cond, name, "ATE %.2f m" % ate, "fails", nfail, flush=True)
pickle.dump(res, open(f"{OUT}/traj.pkl", "wb")); print("saved")
