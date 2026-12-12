# token + photo access check
python3 - <<'PY'
import os, json, urllib.request
t = os.environ.get('MAPILLARY_TOKEN', '')
print('token set', bool(t), len(t))
u = 'https://graph.mapillary.com/images?bbox=135.497,34.700,135.499,34.702&fields=id&limit=3&access_token=' + t
print(json.load(urllib.request.urlopen(u, timeout=60)))
PY
