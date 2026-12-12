import cv2, numpy as np, math
def undistort_pts(u, v, W, H, f, k1, k2):
    s = f * max(W, H); x = (u - W / 2) / s; y = (v - H / 2) / s
    for _ in range(5):
        r2 = x * x + y * y; d = 1 + k1 * r2 + k2 * r2 * r2; x = ((u - W / 2) / s) / d; y = ((v - H / 2) / s) / d
    return x, y
def vanishing(img, cam):
    H, W = img.shape[:2]; f, k1, k2 = (list(cam) + [0, 0, 0])[:3]
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); e = cv2.Canny(cv2.GaussianBlur(g, (5, 5), 0), 60, 160)
    e[:int(H * 0.45)] = 0
    L = cv2.HoughLinesP(e, 1, np.pi / 180, 60, minLineLength=W // 20, maxLineGap=10)
    if L is None: return None
    segs = []
    for x1, y1, x2, y2 in L.reshape(-1, 4).tolist():
        a = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
        if 15 < a < 80 or 100 < a < 165:
            p1 = undistort_pts(x1, y1, W, H, f, k1, k2); p2 = undistort_pts(x2, y2, W, H, f, k1, k2)
            segs.append((p1, p2, math.hypot(x2 - x1, y2 - y1)))
    if len(segs) < 4: return None
    lines = [np.cross([*p1, 1], [*p2, 1]) for p1, p2, _ in segs]; w = [s[2] for s in segs]
    best = None; rng = np.random.default_rng(0)
    for _ in range(300):
        i, j = rng.choice(len(lines), 2, replace=False); p = np.cross(lines[i], lines[j])
        if abs(p[2]) < 1e-9: continue
        p = p / p[2]
        if abs(p[0]) > 1.0 or abs(p[1]) > 0.6: continue
        sc = 0
        for l, ww in zip(lines, w):
            d = abs(l @ p) / math.hypot(l[0], l[1])
            if d < 0.006: sc += ww
        if not best or sc > best[0]: best = (sc, p[:2])
    return best[1] if best else None
def ipm_vp(img, cam, vp, h=1.3, lat=(-8, 8), fwd=(4, 28), res=0.05):
    H, W = img.shape[:2]; f, k1, k2 = (list(cam) + [0, 0, 0])[:3]; s = f * max(W, H)
    F = np.array([vp[0], vp[1], 1.0]); F /= np.linalg.norm(F)
    up = np.array([0, -1.0, 0]); up = up - F * (up @ F); up /= np.linalg.norm(up)
    Rt = np.cross(up, F); Rt /= np.linalg.norm(Rt)   # camera x points right
    if Rt[0] < 0: Rt = -Rt
    xs = np.arange(lat[0], lat[1], res); ys = np.arange(fwd[1], fwd[0], -res)
    gx, gy = np.meshgrid(xs, ys)
    P = gx[..., None] * Rt + gy[..., None] * F - h * up
    z = P[..., 2]; xn = P[..., 0] / z; yn = P[..., 1] / z
    r2 = xn ** 2 + yn ** 2; d = 1 + k1 * r2 + k2 * r2 ** 2
    u = (xn * d * s + W / 2).astype(np.float32); v = (yn * d * s + H / 2).astype(np.float32)
    bad = z <= 0.1; u[bad] = -1; v[bad] = -1
    return cv2.remap(img, u, v, cv2.INTER_LINEAR, borderValue=(0, 0, 0))
