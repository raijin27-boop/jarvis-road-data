# Read a front-facing road arrow from its white shape (no camera direction needed): straight / left / right / straight+left /
# straight+right; 'dash' for the arrow-with-dashes marking (not a lane arrow); None when unclear.
import cv2, numpy as np
def comps(crop):
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY); hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    _, m = cv2.threshold(cv2.GaussianBlur(g, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m[hsv[..., 1] > 80] = 0
    return cv2.connectedComponentsWithStats(m, 8)
def deskew(crop):
    n, lab, st, cen = comps(crop)
    if n < 2: return crop
    ys, xs = np.where(lab > 0)
    if len(xs) < 20: return crop
    # the line through all the white (arrow + dashes) gives the travel direction in the picture
    c = np.cov(np.vstack([xs, ys])); ev, evec = np.linalg.eigh(c); v = evec[:, 1]
    ang = np.degrees(np.arctan2(v[0], v[1]))
    if ang > 90: ang -= 180
    if ang < -90: ang += 180
    if abs(ang) < 4 or abs(ang) > 60: return crop
    h, w = crop.shape[:2]; M = cv2.getRotationMatrix2D((w / 2, h / 2), -ang, 1.0)
    big = cv2.warpAffine(crop, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return big
def read(crop):
    crop = deskew(crop)
    n, lab, st, cen = comps(crop)
    if n < 2: return None
    H, W = lab.shape
    i = 1 + int(np.argmax(st[1:, 4])); x, y, w, h, a = st[i]
    if a < 40 or h < 12: return None
    # dashes: two or more smaller blobs below the arrow, roughly under it
    below = [j for j in range(1, n) if j != i and cen[j][1] > y + h * 0.5 and abs(cen[j][0] - (x + w / 2)) < w * 0.8 and 0.02 * a < st[j, 4] < 0.7 * a]
    if len(below) >= 1 and h < 1.3 * w: return 'dash'
    m = (lab[y:y + h, x:x + w] == i)
    if w > 2.4 * h: return None
    bot = m[int(h * 0.7):]; by, bx = np.where(bot)
    if len(bx) == 0: return None
    stem = np.median(bx); sw = max(2.0, bot.sum(1)[bot.sum(1) > 0].mean())
    # runs per row in the upper 65 %
    two = 0; side = 0; rows = 0
    for r in range(int(h * 0.05), int(h * 0.65)):
        row = m[r].astype(np.int8); edges = np.flatnonzero(np.diff(np.r_[0, row, 0]))
        runs = list(zip(edges[::2], edges[1::2]))
        if not runs: continue
        rows += 1
        if len(runs) >= 2:
            two += 1
            c = [(s + e) / 2 for s, e in runs]; far = max(c, key=lambda v: abs(v - stem)); side += np.sign(far - stem)
    top = m[:max(2, int(h * 0.25))]; ty, tx = np.where(top)
    if len(tx) == 0: return None
    dx = (tx.mean() - stem) / max(w, 1)
    if rows and two / rows > 0.25:
        return 'left;through' if side < 0 else 'through;right'
    if abs(dx) < 0.12: return 'through'
    return 'left' if dx < 0 else 'right'
