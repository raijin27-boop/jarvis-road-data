import cv2, numpy as np, json, collections, sys
from ipm import ipm
RES = 0.05
def analyse(img, meta, dbg=None):
    b = ipm(img, meta, lat=(-8, 8), fwd=(4, 28), res=RES)
    g = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY); hsv = cv2.cvtColor(b, cv2.COLOR_BGR2HSV)
    valid = (b.sum(2) > 0).astype(np.uint8)
    bg = cv2.medianBlur(g, 41)
    white = ((g.astype(int) - bg > 35) & (hsv[..., 1] < 60) & (valid > 0)).astype(np.uint8)
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(white, 8)
    H, W = white.shape; lines = []; arrows = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        hm, wm = h * RES, w * RES
        if a < 60: continue
        if hm > 2.0 and wm < 0.45 and a / (w * h) > 0.4: lines.append((x + w / 2, hm)); continue
        if 2.2 <= hm <= 7.5 and 0.3 <= wm <= 2.6 and y > 2 and y + h < H - 2:
            m = (lab[y:y + h, x:x + w] == i)
            arrows.append((x, y, w, h, m))
    # road quality: at least two near-vertical lines
    if len(lines) < 2: return None
    lx = sorted(set(round(l[0] / 10) * 10 for l in lines))
    res = []
    for x, y, w, h, m in arrows:
        hh = m.shape[0]; bot = m[int(hh * 0.55):]
        cols = np.where(bot.any(0))[0]
        if len(cols) == 0: continue
        stem = np.median(np.where(bot)[1])
        top = m[:int(hh * 0.5)]; ty, tx = np.where(top)
        if len(tx) == 0: continue
        d = (tx - stem) * RES
        far_l = (d < -0.45).sum() / len(tx); far_r = (d > 0.45).sum() / len(tx)
        tip = m[:max(2, int(hh * 0.12))]; tipc = np.where(tip.any(0))[0]
        straight = len(tipc) > 0 and abs(np.mean(tipc) - stem) * RES < 0.3
        asym = far_l - far_r
        if straight and abs(asym) < 0.12: k = 'through'
        elif straight and asym >= 0.12: k = 'left;through'
        elif straight and asym <= -0.12: k = 'through;right'
        elif asym > 0: k = 'left'
        else: k = 'right'
        cx = x + stem
        lane = sum(1 for l in lx if l < cx)
        res.append((lane, cx, k, y * RES))
    if dbg is not None:
        vis = b.copy(); vis[white > 0] = (0, 255, 255)
        for lane, cx, k, yy in res: cv2.putText(vis, k[:6] + str(lane), (int(cx) - 20, int(yy / RES) + 10), 0, 0.5, (0, 0, 255), 2)
        dbg.append(vis)
    return dict(lines=lx, arrows=res)
def vote(frames):
    lanes = collections.defaultdict(collections.Counter)
    for fr in frames:
        if not fr: continue
        for lane, cx, k, yy in fr['arrows']: lanes[lane][k] += 1
    if not lanes: return None
    lo = min(lanes); hi = max(lanes)
    return '|'.join(lanes[i].most_common(1)[0][0] if lanes[i] else '?' for i in range(lo, hi + 1))
if __name__ == '__main__':
    D = json.load(open(sys.argv[1])); base = sys.argv[2]
    by = collections.defaultdict(list)
    for d in D: by[(d['edge'], d['fwd'])].append(d)
    dbg = []; got = 0; ok = 0; rows = []
    for key, ds in by.items():
        frames = []
        for d in ds:
            im = cv2.imread(f"{base}/imgs/{d['edge']}_{int(d['fwd'])}_{d['k']}.jpg")
            if im is None: continue
            frames.append(analyse(im, d, dbg if len(dbg) < 24 else None))
        v = vote(frames); osm = ds[0]['osm']
        osm_n = '|'.join(x.replace('slight_', '') for x in osm.split('|'))
        rows.append((osm, v, sum(1 for f in frames if f)))
        if v: got += 1; ok += v == osm_n
    for r in rows: print(r)
    print('approaches', len(by), 'read', got, 'exact', ok)
    if dbg:
        t = [cv2.resize(x, (160, 240)) for x in dbg[:24]]
        cv2.imwrite('/tmp/dbg.jpg', np.vstack([np.hstack(t[i:i + 8]) for i in range(0, len(t) - len(t) % 8, 8)]))
