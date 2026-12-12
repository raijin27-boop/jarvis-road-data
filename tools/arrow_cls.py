# Classify a cropped road arrow by matching its white shape against drawn templates of the Japanese lane arrows
# (straight / left / right / straight+left / straight+right), after stretching the crop back from the camera's squash.
import cv2, numpy as np
S = 64
def _poly(img, pts): cv2.fillPoly(img, [np.array(pts, np.int32)], 255)
def templates():
    T = {}
    def base(): return np.zeros((S * 2, S), np.uint8)       # tall: 2:1 like a real arrow (about 5 m x 2.5 m bounding box)
    # straight: stem + head at top
    t = base(); cv2.rectangle(t, (27, 40), (37, 127), 255, -1); _poly(t, [(32, 0), (12, 44), (52, 44)]); T['through'] = t
    # left: stem then bend to the left with head pointing left
    t = base(); cv2.rectangle(t, (35, 40), (45, 127), 255, -1); cv2.rectangle(t, (14, 40), (45, 50), 255, -1); _poly(t, [(0, 45), (18, 25), (18, 65)]); T['left'] = t
    t = cv2.flip(T['left'], 1); T['right'] = t
    # straight + left
    t = T['through'].copy(); cv2.rectangle(t, (8, 60), (32, 70), 255, -1); _poly(t, [(0, 65), (12, 48), (12, 82)]); T['left;through'] = t
    T['through;right'] = cv2.flip(T['left;through'], 1)
    return {k: cv2.resize(v, (S, S * 2)) for k, v in T.items()}
TPL = templates()
def mask_of(crop):
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m[hsv[..., 1] > 90] = 0                                   # not blue / coloured paint
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2: return None
    i = 1 + int(np.argmax(st[1:, 4])); x, y, w, h, a = st[i]
    if a < 30: return None
    return (lab[y:y + h, x:x + w] == i).astype(np.uint8) * 255
def classify(crop):
    m = mask_of(crop)
    if m is None: return None, 0.0
    h, w = m.shape
    if w > 3.2 * h or w < 6: return None, 0.0                 # a side view (wide and flat) or a sliver
    best = (None, 0.0)
    for k, t in TPL.items():
        mm = cv2.resize(m, (S, S * 2), interpolation=cv2.INTER_AREA) > 127
        tt = t > 127; iou = (mm & tt).sum() / max(1, (mm | tt).sum())
        if iou > best[1]: best = (k, iou)
    return best
