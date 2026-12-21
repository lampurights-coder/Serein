import urllib.request as req,json
from pathlib import Path
base='http://127.0.0.1:18765'
def get(p):
 return req.urlopen(base+p,timeout=10).read()
print('status',json.loads(get('/health'))['gpu_live'])
print('demo',json.loads(get('/demo'))['usage'])
raw=Path('/talie-hdd/00/tasks/ardalan/exports/mask2former-swinl-car-damage/samples/022911.jpg').read_bytes()
def post(p):
 data=b'--testfile\r\nContent-Disposition: form-data; name="file"; filename="022911.jpg"\r\nContent-Type: image/jpeg\r\n\r\n'+raw+b'\r\n--testfile--\r\n'
 return json.load(req.urlopen(req.Request(base+p,data=data,headers={'Content-Type':'multipart/form-data; boundary=testfile'}),timeout=10))
for p in ['/car-part','/car-damage']:
 r=post(p)
 print(p,r['timings'],r['gpu'],len(r.get('parts',[])),len(r.get('inspection',{}).get('panels',[])))
 assert get('/inspections/'+r['id']+'/image/original')==raw
 assert json.loads(get('/inspections/'+r['id']))==r
print('metrics',len(get('/metrics')))
print('PASS')