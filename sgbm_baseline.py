"""OpenCV BM / SGBM baselines on MiddEval3 trainingQ, same metrics as eval_middlebury.py (nocc mask, px).

Usage: python sgbm_baseline.py [scene_root]   (default data/middlebury/MiddEval3/trainingQ)
"""
import sys, time
import cv2
import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from middlebury import list_scenes, load_scene  # noqa: E402

root = sys.argv[1] if len(sys.argv) > 1 else "data/middlebury/MiddEval3/trainingQ"


def make(method, ndisp):
    nd = int(np.ceil(ndisp / 16) * 16)
    if method == "BM":
        m = cv2.StereoBM_create(numDisparities=nd, blockSize=11)
        m.setUniquenessRatio(10)
        return m, True
    mode = {"SGBM": cv2.STEREO_SGBM_MODE_SGBM, "SGBM_3WAY": cv2.STEREO_SGBM_MODE_SGBM_3WAY,
            "SGBM_HH": cv2.STEREO_SGBM_MODE_HH}[method]
    bs = 5
    return cv2.StereoSGBM_create(minDisparity=0, numDisparities=nd, blockSize=bs, P1=8 * 3 * bs * bs,
                                 P2=32 * 3 * bs * bs, disp12MaxDiff=1, uniquenessRatio=10,
                                 speckleWindowSize=100, speckleRange=2, preFilterCap=63, mode=mode), False


for method in ["BM", "SGBM", "SGBM_3WAY", "SGBM_HH"]:
    rows = []
    for s in list_scenes(root):
        sc = load_scene(s)
        L = (sc["left"][0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        R = (sc["right"][0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        m, gray = make(method, sc["calib"]["ndisp"])
        if gray:
            L, R = cv2.cvtColor(L, cv2.COLOR_RGB2GRAY), cv2.cvtColor(R, cv2.COLOR_RGB2GRAY)
        m.compute(L, R)  # warm-up
        t = time.perf_counter()
        d = m.compute(L, R).astype(np.float32) / 16.0
        dt = time.perf_counter() - t
        gt = sc["disp0"].numpy()
        mask = sc["nocc0"].numpy()
        valid = d > 0
        # fill invalid with nearest valid to the left (Middlebury-style "dense" eval)
        dd = d.copy()
        for y in range(dd.shape[0]):
            last = 0.0
            for x in range(dd.shape[1]):
                if valid[y, x]:
                    last = dd[y, x]
                else:
                    dd[y, x] = last
        e = np.abs(dd - gt)[mask]
        rows.append((sc["name"], e.mean(), (e > 1).mean() * 100, (e > 2).mean() * 100, valid[mask].mean() * 100, dt))
    a = np.array([r[1:] for r in rows])
    print(f"{method:10s} EPE {a[:,0].mean():5.2f}  bad1 {a[:,1].mean():5.1f}%  bad2 {a[:,2].mean():5.1f}%  "
          f"density {a[:,3].mean():5.1f}%  time {a[:,4].mean()*1000:6.1f} ms/pair")
