import json
from serein.inference import worker as e
from serein.review import luna
from pathlib import Path
from functools import partial
print(e.setup())
from serein.review import car_report
data=(e.HERE/'swin_engine/samples/022911.jpg').read_bytes()
obj=e.orient_and_run(partial(e.resident.predict,damage_model='both',compact=True),data,-1,False,'balanced',.30,.30)
print(obj["timings_ms"])
info={}
luna.usage.set(info)
out=car_report.complete(obj,True,True)
print(out['report']['inspection']['review'],info)
print(out['report']['inspection']['panels'][:1])
from serein.review.car_report import encode
sample=dict(inspection=out['report']['inspection'],usage=info,timings=out['timings_ms'],view=out['viewpoint']['view'],shape=list(out['input_size']),name='022911.jpg',mode='vlm-call')
for k,im in zip(['clean','marked'],out['_scene']):sample[k]=encode(im)
Path('../tests/demo.json').write_text(json.dumps(sample))
print('PASS')
