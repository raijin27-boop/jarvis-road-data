#!/usr/bin/env python3
# MLY_LANE_IMGS_20261212: save the approach photos (1024 px) for a few Osaka approaches with OSM turn:lanes -- to design our own arrow reader.
import os, sys, json, math, time, urllib.request, urllib.parse
TOK = os.environ['MAPILLARY_TOKEN']; APP = json.load(open(sys.argv[1])); OUT = sys.argv[2]; N = int(sys.argv[3])
os.makedirs(OUT + '/imgs', exist_ok=True)
def api(path, **q):
    q['access_token'] = TOK; u = 'https://graph.mapillary.com/' + path + '?' + urllib.parse.urlencode(q)
    for i in range(4):
        try:
            with urllib.request.urlopen(u, timeout=60) as r: return json.load(r)
        except Exception as e: print('api', path, e, flush=True); time.sleep(2 * (i + 1))
    return {}
def m(a, b): return math.hypot((a[0] - b[0]) * 111320 * math.cos(math.radians(a[1])), (a[1] - b[1]) * 110540)
done = []
for ap in APP:
    if len(done) >= N: break
    j = (ap['lon'], ap['lat']); br = ap['bearing']
    c = (j[0] - 30 * math.sin(math.radians(br)) / (111320 * math.cos(math.radians(j[1]))), j[1] - 30 * math.cos(math.radians(br)) / 110540); d = 0.0006
    ims = api('images', bbox=f'{c[0]-d},{c[1]-d},{c[0]+d},{c[1]+d}', fields='id,computed_compass_angle,computed_geometry,captured_at,camera_type,thumb_2048_url,thumb_1024_url,camera_parameters,computed_altitude,computed_rotation,height,width', limit=200).get('data', [])
    good = []
    for im in ims:
        g = (im.get('computed_geometry') or {}).get('coordinates'); a = im.get('computed_compass_angle')
        if not g or a is None or im.get('camera_type') not in ('perspective', None) or 'thumb_2048_url' not in im or not im.get('camera_parameters'): continue
        if abs((a - br + 180) % 360 - 180) > 30: continue
        dj = m(g, j)
        if 12 <= dj <= 70: good.append((abs(dj - 25), dj, im))
    good.sort(key=lambda t: t[0])
    for k, (_, dj, im) in enumerate(good[:int(os.environ.get('PER', '2'))]):
        with urllib.request.urlopen(im[os.environ.get('THUMB', 'thumb_1024_url')], timeout=60) as r: open(f"{OUT}/imgs/{ap['edge']}_{int(ap['fwd'])}_{k}.jpg", 'wb').write(r.read())
        done.append(dict(edge=ap['edge'], fwd=ap['fwd'], k=k, osm=ap['osm'], dj=round(dj), id=im['id'], cam=im.get('camera_parameters'), rot=im.get('computed_rotation'), alt=im.get('computed_altitude'), w=im.get('width'), h=im.get('height'), compass=im.get('computed_compass_angle'), bearing=br))
    print(ap['edge'], ap.get('name',''), 'raw', len(ims), 'good', len(good), flush=True)
json.dump(done, open(OUT + '/lane-imgs.json', 'w'), indent=0)
