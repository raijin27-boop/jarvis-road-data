#!/usr/bin/env python3
# Arrow classifier from a few eye labels (DINOv2-small features + logistic regression; left/right labels doubled by mirroring),
# then the lane order per approach: arrows in one row across the photo, left to right; checked against OSM turn:lanes.
import json, sys, os, collections, numpy as np, torch
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModel
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
CR = sys.argv[1]; LAB = json.load(open(sys.argv[2])); OUT = sys.argv[3]
rows = json.load(open(os.path.join(CR, 'crops.json')))
proc = AutoImageProcessor.from_pretrained('facebook/dinov2-small'); model = AutoModel.from_pretrained('facebook/dinov2-small').eval()
def emb(ims):
    out = []
    for i in range(0, len(ims), 32):
        with torch.no_grad():
            x = proc(images=ims[i:i + 32], return_tensors='pt'); o = model(**x)
        out.append(torch.cat([o.last_hidden_state[:, 0], o.last_hidden_state[:, 1:].mean(1)], 1).numpy())
    return np.vstack(out)
FLIP = {'left': 'right', 'right': 'left', 'left;through': 'through;right', 'through;right': 'left;through'}
names = [r['crop'] for r in rows]; have = set(names)
lab = {k: v for k, v in LAB.items() if k in have}
X, y = [], []
L = [(k, v) for k, v in lab.items()]
ims = [Image.open(os.path.join(CR, 'crops', k)).convert('RGB') for k, _ in L]
E = emb(ims); Ef = emb([ImageOps.mirror(i) for i in ims])
for (k, v), e, ef in zip(L, E, Ef):
    X.append(e); y.append(v); X.append(ef); y.append(FLIP.get(v, v))
X = np.array(X); y = np.array(y)
clf = LogisticRegression(max_iter=4000, C=0.5, class_weight='balanced')
# leave-pairs-out check on the eye labels (both copies of a crop in the same fold)
groups = np.repeat(np.arange(len(L)), 2); from sklearn.model_selection import GroupKFold
pred = cross_val_predict(clf, X, y, groups=groups, cv=GroupKFold(5))
acc = collections.Counter(); conf = collections.Counter()
for t, p in zip(y[::2], pred[::2]): acc[t == p] += 1; conf[(t, p)] += 1
print('eye-label check', dict(acc), flush=True); print(sorted(conf.items(), key=lambda kv: -kv[1])[:20], flush=True)
clf.fit(X, y)
allims = [Image.open(os.path.join(CR, 'crops', n)).convert('RGB') for n in names]
EA = emb(allims); P = clf.predict_proba(EA); cls = clf.classes_
for r, p in zip(rows, P): r['cls'] = cls[int(np.argmax(p))]; r['p'] = float(np.max(p))
json.dump(rows, open(os.path.join(OUT, 'crops-cls.json'), 'w'), indent=0)
# lanes per approach
by = collections.defaultdict(list)
for r in rows: by[(r['edge'], r['fwd'], r['osm'])].append(r)
LANE = {'through', 'left', 'right', 'left;through', 'through;right'}
res = []; exact = readn = 0
for (e, f, osm), rs in by.items():
    n = len(osm.split('|')); per = collections.defaultdict(list)
    for r in rs: per[r['image']].append(r)
    votes = collections.defaultdict(collections.Counter); used = 0
    for im, a in per.items():
        a = [r for r in a if r['cls'] in LANE and r['p'] > 0.6]
        if not a: continue
        low = max(r['bottom'] for r in a); row = sorted([r for r in a if r['bottom'] > low - 0.07], key=lambda r: r['cx'])
        if len(row) != n: continue
        used += 1
        for i, r in enumerate(row): votes[i][r['cls']] += 1
    seq = '|'.join(votes[i].most_common(1)[0][0] for i in range(n)) if used else None
    truth = '|'.join(x.replace('slight_', '') for x in osm.split('|'))
    if seq: readn += 1; exact += seq == truth
    res.append(dict(edge=e, fwd=f, osm=osm, seq=seq, photos=used))
    print(osm, '||', seq, used, flush=True)
print('approaches', len(by), 'read', readn, 'exact', exact)
json.dump(res, open(os.path.join(OUT, 'lanes.json'), 'w'), indent=0)
