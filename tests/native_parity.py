import io
from pathlib import Path
import numpy as np,time
from PIL import Image,ImageOps
from serein.native import decode,overlap,shade
root=Path('/talie-hdd/00/tasks/ardalan/exports/mask2former-swinl-car-damage')
n=0
for p in sorted((root/'samples').glob('*.jpg'))[:16]:
 d=p.read_bytes()
 with Image.open(io.BytesIO(d)) as im:
    got=np.array(decode(im,d))
    truth=np.array(ImageOps.exif_transpose(im).convert('RGB'))
    assert np.array_equal(got,truth)
    n+=1
print('JPEG parity',n)
g=np.random.default_rng(42)
a=g.random((820,1024))>.7
b=g.random((820,1024))>.3
for j in range(1,100):
 x=a[j:,:-j];y=b[:-j,j:]
 assert overlap(x,y)==int(np.count_nonzero(x&y))
print('99 strided overlap tests passed')
for f in [lambda:overlap(a,b),lambda:np.count_nonzero(a&b)]:
 ts=[]
 for k in range(500):
    t=time.perf_counter_ns();f();ts.append((time.perf_counter_ns()-t)/1000)
 print('median microseconds',np.median(ts))
