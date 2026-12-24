"""Offline OpenCV diagnostics for short clips, including optional reference matching."""
import argparse
import json


import cv2
import numpy as np


def frames(path):
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if len(out) < 2 or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Expected a readable clip with two or more frames and valid FPS.")
    return out, fps


def ssim(a, b):
    a, b = a.astype(np.float32), b.astype(np.float32)
    mu1, mu2 = cv2.GaussianBlur(a, (11, 11), 1.5), cv2.GaussianBlur(b, (11, 11), 1.5)
    s1 = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu1 ** 2
    s2 = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu2 ** 2
    s12 = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu1 * mu2
    C1, C2 = 6.5025, 58.5225
    return float((((2 * mu1 * mu2 + C1) * (2 * s12 + C2)) / ((mu1 ** 2 + mu2 ** 2 + C1) * (s1 + s2 + C2))).mean())


def product_mask(gray):
    """Expand bright edges into a candidate region for matching."""
    m = (gray > np.percentile(gray, 97)).astype(np.uint8)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    return m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video")
    parser.add_argument("sheet")
    parser.add_argument("--reference")
    args = parser.parse_args()
    vid, ref_path, sheet = args.video, args.reference, args.sheet
    fr, fps = frames(vid)
    H, W = fr[0].shape[:2]
    g = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in fr]
    if not ref_path:
        ref = g[0]
    else:
        r = cv2.imread(ref_path, cv2.IMREAD_GRAYSCALE)
        if r is None:
            parser.error("Cannot read reference")
        s = min(W / r.shape[1], H / r.shape[0])
        ref = cv2.resize(r, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    orb = cv2.ORB_create(3000)
    kr, dr = orb.detectAndCompute(ref, None)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    rmask = product_mask(ref)
    geo, inl = [], []
    for i in range(0, len(g), max(1, len(g) // 20)):
        kf, df = orb.detectAndCompute(g[i], None)
        if df is None or dr is None or len(kf) < 10:
            inl.append(0)
            continue
        m = [a for a, b in (x for x in bf.knnMatch(dr, df, k=2) if len(x) == 2) if a.distance < 0.75 * b.distance]
        if len(m) < 8:
            inl.append(len(m))
            continue
        src = np.float32([kr[a.queryIdx].pt for a in m])
        dst = np.float32([kf[a.trainIdx].pt for a in m])
        Hm, ok = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
        if Hm is None:
            inl.append(0)
            continue
        inl.append(int(ok.sum()))
        warped = cv2.warpPerspective(ref, Hm, (W, H))
        wm = cv2.warpPerspective(rmask, Hm, (W, H)) > 0
        if wm.sum() < 200:
            continue
        ys, xs = np.where(wm)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        geo.append(ssim(warped[y0:y1, x0:x1], g[i][y0:y1, x0:x1]))
    # Estimate residual flow after global camera compensation.
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    res, glob = [], []
    yy, xx = np.mgrid[0:H:8, 0:W:8]
    pts = np.stack([xx.ravel(), yy.ravel()], 1).astype(np.float32)
    for i in range(1, len(g), 2):
        f = dis.calc(g[i - 1], g[i], None)[::8, ::8].reshape(-1, 2)
        A, _ = cv2.estimateAffinePartial2D(pts, pts + f, method=cv2.LMEDS)
        if A is None:
            continue
        pred = pts @ A[:, :2].T + A[:, 2] - pts
        r = np.linalg.norm(f - pred, axis=1)
        res.append(float(np.percentile(r, 90)))
        glob.append(float(np.linalg.norm(pred, axis=1).mean()))
    lum = np.array([x.mean() for x in g])
    out = dict(frames=len(fr), fps=round(fps, 2), size=f"{W}x{H}", seconds=round(len(fr)/fps, 2),
               bright_region_ssim_mean=round(float(np.mean(geo)), 3) if geo else None,
               mean_inliers=int(np.mean(inl)), matched_samples=len(geo), samples=len(inl),
               residual_flow_px_p90=round(float(np.mean(res)), 3) if res else None,
               camera_px=round(float(np.mean(glob)), 3) if glob else None,
               brightness_delta_std=round(float(np.std(np.diff(lum))), 3))
    sel = np.linspace(0, len(fr) - 1, 6).astype(int)
    tw = 240
    tiles = []
    for i in sel:
        t = cv2.resize(fr[i], (tw, int(H * tw / W)))
        cv2.putText(t, f"{i / max(fps, 1):.1f}s", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        tiles.append(t)
    if not cv2.imwrite(sheet, np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88]):
        raise OSError("Could not write contact sheet")
    print(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    main()
