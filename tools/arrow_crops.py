#!/usr/bin/env python3
# Arrow crops from Mapillary photos at junction approaches: every road-arrow detection Mapillary made in the photo
# (its outline in the picture -- no camera direction needed), cropped from the 2048 px photo, with its left-right place.
import os, sys, json, math, base64, time, urllib.request, urllib.parse, io
import mapbox_vector_tile
from PIL import Image
TOK = os.environ['MAPILLARY_TOKEN']; APP = json.load(open(sys.argv[1])); OUT = sys.argv[2]; PER = int(sys.argv[3])
os.makedirs(OUT + '/crops', exist_ok=True)
def api(path, **q):
    q['access_token'] = TOK; u = 'https://graph.mapillary.com/' + path + '?' + urllib.parse.urlencode(q)
    for i in range(4):
        try:
            with urllib.request.urlopen(u, timeout=60) as r: return json.load(r)
        except Exception as e: time.sleep(2 * (i + 1))
    return {}
def m(a, b): return math.hypot((a[0] - b[0]) * 111320 * math.cos(math.radians(a[1])), (a[1] - b[1]) * 110540)
rows = []
for ai, ap in enumerate(APP):
    j = (ap['lon'], ap['lat']); br = ap['bearing']
    c = (j[0] - 30 * math.sin(math.radians(br)) / (111320 * math.cos(math.radians(j[1]))), j[1] - 30 * math.cos(math.radians(br)) / 110540); d = 0.0006
    ims = api('images', bbox=f'{c[0]-d},{c[1]-d},{c[0]+d},{c[1]+d}', fields='id,computed_compass_angle,computed_geometry,thumb_2048_url,captured_at', limit=200).get('data', [])
    good = []
    for im in ims:
        g = (im.get('computed_geometry') or {}).get('coordinates'); a = im.get('computed_compass_angle')
        if not g or a is None or 'thumb_2048_url' not in im: continue
        if abs((a - br + 180) % 360 - 180) > 30: continue
        dj = m(g, j)
        if 10 <= dj <= 70: good.append((abs(dj - 25), dj, im))
    good.sort(key=lambda t: t[0]); n = 0
    for _, dj, im in good:
        if n >= PER: break
        dets = [x for x in api(im['id'] + '/detections', fields='value,geometry').get('data', []) if 'arrow' in x.get('value', '')]
        if not dets: continue
        I = None
        for k, dt in enumerate(dets):
            try:
                t = mapbox_vector_tile.decode(base64.b64decode(dt['geometry'])); L = list(t.values())[0]; ext = L.get('extent', 4096)
                ring = L['features'][0]['geometry']['coordinates']
                while isinstance(ring[0][0], list): ring = ring[0]
                xs = [p[0] / ext for p in ring]; ys = [1 - p[1] / ext for p in ring]
            except Exception: continue
            if I is None:
                with urllib.request.urlopen(im['thumb_2048_url'], timeout=60) as r: I = Image.open(io.BytesIO(r.read())).convert('RGB')
            W, H = I.size; x0, x1, y0, y1 = min(xs) * W, max(xs) * W, min(ys) * H, max(ys) * H
            pw, ph = (x1 - x0) * 0.25 + 4, (y1 - y0) * 0.25 + 4
            cr = I.crop((int(max(0, x0 - pw)), int(max(0, y0 - ph)), int(min(W, x1 + pw)), int(min(H, y1 + ph))))
            name = f"{ap['edge']}_{int(ap['fwd'])}_{im['id']}_{k}.jpg"; cr.save(f"{OUT}/crops/{name}", quality=90)
            rows.append(dict(crop=name, edge=ap['edge'], fwd=ap['fwd'], osm=ap.get('osm', ''), image=im['id'], dj=round(dj),
                             cx=round((x0 + x1) / 2 / W, 4), bottom=round(y1 / H, 4), w=int(x1 - x0), h=int(y1 - y0), mly=dt['value'].split('arrow--')[-1]))
        n += 1
    print(ai, ap['edge'], ap.get('osm'), 'photos', len(good), 'used', n, flush=True)
json.dump(rows, open(OUT + '/crops.json', 'w'), indent=0)
