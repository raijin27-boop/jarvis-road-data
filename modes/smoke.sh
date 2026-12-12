python3 - <<'PY'
import os, json, urllib.request, urllib.error
t = os.environ.get('MAPILLARY_TOKEN', '')
for q in ['images?bbox=135.4975,34.7005,135.4995,34.7025&fields=id&limit=3', 'images?bbox=135.4975,34.7005,135.4995,34.7025&fields=id,thumb_2048_url&limit=3']:
    u = 'https://graph.mapillary.com/' + q + '&access_token=' + t
    try: print(q, 'ok', len(json.load(urllib.request.urlopen(u, timeout=60)).get('data', [])))
    except urllib.error.HTTPError as e: print(q, 'http', e.code, e.read()[:200].decode('utf-8', 'replace').replace(t, '***'))
    except Exception as e: print(q, 'error', type(e).__name__)
PY
