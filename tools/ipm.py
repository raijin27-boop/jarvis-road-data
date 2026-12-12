import cv2, numpy as np, json, math, sys
def rodrigues(r): R, _ = cv2.Rodrigues(np.array(r, float)); return R
def ipm(img, meta, h=1.35, lat=(-9, 9), fwd=(4, 34), res=0.05):
    H, W = img.shape[:2]; f, k1, k2 = (meta['cam'] + [0, 0, 0])[:3]
    R = rodrigues(meta['rot']); c = math.radians(meta['compass'])
    F = np.array([math.sin(c), math.cos(c), 0]); Rt = np.array([math.cos(c), -math.sin(c), 0])
    xs = np.arange(lat[0], lat[1], res); ys = np.arange(fwd[1], fwd[0], -res)
    gx, gy = np.meshgrid(xs, ys)
    P = gx[..., None] * Rt + gy[..., None] * F + np.array([0, 0, -h])
    Xc = P @ R.T
    z = Xc[..., 2]; xn = Xc[..., 0] / z; yn = Xc[..., 1] / z
    r2 = xn ** 2 + yn ** 2; d = 1 + k1 * r2 + k2 * r2 ** 2
    s = f * max(W, H)
    u = (xn * d * s + W / 2).astype(np.float32); v = (yn * d * s + H / 2).astype(np.float32)
    bad = z <= 0.1; u[bad] = -1; v[bad] = -1
    return cv2.remap(img, u, v, cv2.INTER_LINEAR, borderValue=(0, 0, 0))
if __name__ == '__main__':
    D = json.load(open('/tmp/li/lane-imgs.json'))
    out = []
    for d in D[:12]:
        im = cv2.imread(f"/tmp/li/imgs/{d['edge']}_{int(d['fwd'])}_{d['k']}.jpg")
        b = ipm(im, d); b = cv2.resize(b, (180, 300))
        cv2.putText(b, d['osm'][:22], (2, 12), 0, 0.33, (0, 255, 255), 1)
        out.append(b)
    S = np.hstack(out[:6]); S2 = np.hstack(out[6:12]); cv2.imwrite('/tmp/ipm.jpg', np.vstack([S, S2]))
