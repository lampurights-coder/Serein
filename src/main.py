from pathlib import Path
import sys,os,asyncio,base64,time,json,io
from functools import partial
from uuid import uuid4
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'/'deps'))
sys.path.append(str(Path(__file__).resolve().parent))
import engine as e
from fastapi import File,Form,UploadFile,HTTPException,Query
from fastapi.responses import FileResponse,Response
import gpu,storage,telemetry,luna
from PIL import Image
from contextlib import suppress
app=e.app
for route in app.routes:
    if hasattr(route,'include_in_schema'):route.include_in_schema=False

@app.get('/',include_in_schema=False)
@app.get('/serein',include_in_schema=False)
def index():
    return FileResponse(ROOT/'web/index.html')

@app.get('/logo.png',include_in_schema=False)
def logo():return FileResponse(ROOT/'web/logo.png')

@app.get('/health',tags=['Service'])
async def health():
    h=await e.health()
    h.update(service='Serein',luna_configured=luna.KEY.is_file(),monitoring='/metrics',gpu_live=gpu.read(),rust=True)
    return h

@app.get('/config',tags=['Service'])
def config():
    return dict(confidence=.30,match_iou=.30,view='balanced',max_mib=16,model=luna.model,
        rate_usd_per_million=dict(input=.10,cached=.01,output=.50),
        comparison_enabled=os.environ.get('SEREIN_REVIEW_V3')=='1' and bool(os.environ.get('SEREIN_REVIEW_OWNER_KEY')),
        cost_basis='OpenAI standard token estimate only. Local GPU electricity and overhead excluded.',
        image_storage='SQLite on the RTX 3090',luna_transport='direct HTTPS')

app.get('/metrics',include_in_schema=False)(telemetry.metrics)
app.get('/inspections',tags=['History'])(storage.history)
@app.get('/inspections/{key}',tags=['History'])
def report(key:str):return storage.fetch(key)
@app.get('/inspections/{key}/image/{kind}',include_in_schema=False)
def image(key:str,kind:str):
    if kind not in ('clean','marked','original'):raise HTTPException(404)
    raw=storage.fetch(key,kind)
    if kind=='original':
        return Response(raw,media_type='application/octet-stream',headers={'Content-Disposition':'attachment; filename="original-image"'})
    return Response(raw,media_type='image/jpeg')

def ms(t):return round((time.perf_counter()-t)*1000,2)
def predict(data,mode,conf,parts_conf,adaptive,rotation,force,capture_review=False):
    ispart=mode=='car-part'
    runner=partial(e.resident.predict,damage=not ispart,damage_model='both',damage_conf=conf,compact=True,capture_review=capture_review)
    with gpu.Peak() as peak:
        result=e.orient_and_run(runner,data,rotation,force,adaptive,parts_conf,parts_conf)
    result['gpu']=peak.result()
    return result

def assemble(result,mode,name,conf,parts_conf,record_id=None):
    from car_report import complete,encode
    info=dict(attempted=False,cost_usd=0.)
    started=time.perf_counter()
    timings=result['timings_ms']
    local=timings['total']
    rec=dict(mode=mode,name=name,shape=list(result['input_size']),view=result['viewpoint']['view'],
             rotation=result['rotation'],gpu=result['gpu'],usage=info,damage_threshold=conf,parts_threshold=parts_conf)
    if mode=='car-part':
        scene,rec['parts']=result.pop('_scene')
    else:
        token=luna.usage.set(info)
        link=luna.inspection_id.set(record_id)
        try:result=complete(result,mode=='vlm-call',True)
        finally:
            luna.usage.reset(token)
            luna.inspection_id.reset(link)
        rec['inspection']=result['report']['inspection']
        scene=result.pop('_scene')
        for key in ('damage','sam_damage'):
            timings['swin' if key=='damage' else 'sam_damage']=result['report'][key]['inference_ms']
    clean,marked=[base64.b64decode(encode(x)) for x in scene]
    timings['vlm']=info.get('vlm_ms',0)
    timings['inference_ms']=local
    timings['total']=round(local+ms(started),2)
    timings['postprocess']=round(max(0,timings['total']-local-timings['vlm']),2)
    timings.pop('report',None)
    rec['timings']=timings
    if record_id is not None:rec['id']=record_id
    return rec,clean,marked

# Bound the amount of image data retained while remote reviews wait.
pending=asyncio.Semaphore(3)
review_lock=asyncio.Lock()
async def handle(mode,file,conf,parts_conf,adaptive,rotation,force):
    if rotation not in (-1,0,90,180,270) or adaptive not in ('off','balanced','speed'):
        raise HTTPException(422,"Invalid rotation or prompt setting")
    if pending.locked() or e.lock.locked() or (mode=='vlm-call' and review_lock.locked()):
        raise HTTPException(429,"Another inspection is running. Try again shortly.")
    storage.space()
    async with pending:
        if mode=='vlm-call':await review_lock.acquire()
        try:
            data=await file.read(e.MAX+1)
            if len(data)>e.MAX:raise HTTPException(413,'Maximum 16 MiB.')
            name=Path((file.filename or 'photo').replace(chr(92),'/')).name[:160]
            async with e.lock:
                result=await asyncio.get_running_loop().run_in_executor(e.pool,predict,data,mode,conf,parts_conf,adaptive,rotation,force)
            rec,clean,marked=await asyncio.to_thread(assemble,result,mode,name,conf,parts_conf,uuid4().hex)
            telemetry.observe(rec)
            return await asyncio.to_thread(storage.save,rec,data,clean,marked)
        except HTTPException as exc:
            telemetry.errors.labels(mode,str(exc.status_code)).inc()
            raise
        except Exception:
            telemetry.errors.labels(mode,'500').inc()
            raise
        finally:
            if mode=='vlm-call':review_lock.release()

def endpoint(mode,summary):
    @app.post('/'+mode,tags=['Inspection'],summary=summary,operation_id=mode.replace('-','_'))
    async def run(file:UploadFile=File(...),damage_conf:float=Form(.3,ge=.1,le=1),
                  parts_conf:float=Form(.3,ge=.1,le=1),adaptive:str=Form('balanced'),
                  rotation:int=Form(-1),force:bool=Form(False)):
        return await handle(mode,file,damage_conf,parts_conf,adaptive,rotation,force)

endpoint('car-part','Locate parts with SAM and YOLO, without damage detection')
endpoint('car-damage','Report damaged parts using Swin-L and SAM locally')
endpoint('vlm-call','Review a local damage report directly with OpenAI Luna (one paid call when eligible)')

@app.get('/demo',include_in_schema=False)
def demo():
    return storage.fetch((ROOT/'data/sample-id').read_text().strip())

from urllib.request import urlopen
from urllib.parse import urlencode
import math
@app.get('/monitoring',tags=['Service'])
def monitoring():
    """Fixed queries against the private Prometheus instance. Times shown in UTC."""
    now=int(time.time())
    query='{__name__=~"serein_gpu_process_bytes|serein_gpu_util_pct|serein_gpu_power_w|serein_last_image_inference_seconds|serein_last_image_api_cost_usd|serein_gpu_free_bytes",job="serein"}'
    params=urlencode(dict(query=query,start=now-1800,end=now,step=10))
    try:
        with urlopen('http://127.0.0.1:9090/api/v1/query_range?'+params,timeout=3) as res:
            data=json.load(res)['data']['result']
        series=[]
        for item in data:
            name=item['metric']['__name__']
            vals=[[t,float(v)] for t,v in item['values'] if math.isfinite(float(v))]
            if vals:series.append(dict(name=name,endpoint=item['metric'].get('endpoint'),values=vals))
        return dict(series=series,window_minutes=30)
    except Exception:
        raise HTTPException(503,'Prometheus unavailable')

# Separate loopback pricing worker. No pricing calls in the GPU inference path.
from pydantic import BaseModel, Field
from urllib.request import Request, build_opener, ProxyHandler
from urllib.error import HTTPError
import re
class PartPriceRequest(BaseModel):
    inspection_id:str=Field(pattern=r'^[0-9a-f]{32}$')
    car:str=Field(min_length=2,max_length=68)
    part:str=Field(min_length=2,max_length=60)

def price_proxy(path,payload=None):
    try:
        r=Request("http://127.0.0.1:8767/"+path,data=json.dumps(payload).encode() if payload else None,headers={'Content-Type':'application/json'})
        with build_opener(ProxyHandler({})).open(r,timeout=130) as response:
            return json.load(response)
    except HTTPError as err:
        try:detail=json.load(err)['detail']
        except Exception:detail='Pricing service returned an error'
        raise HTTPException(err.code,detail)
    except Exception:
        raise HTTPException(503,'Pricing service unavailable. Inspections are unaffected.')

@app.post('/prices',tags=['Part prices'],summary='Check one high-agreement part from a Luna report')
def part_price(body:PartPriceRequest):
    return price_proxy('quote',body.model_dump())

@app.get('/prices/health',tags=['Part prices'])
def pricing_status():return price_proxy('health')

@app.get('/prices/{iid}',tags=['Part prices'])
def saved_price(iid:str):
    if not re.fullmatch('[0-9a-f]{32}',iid):raise HTTPException(422,'Invalid report ID')
    return price_proxy('history/'+iid)


from review.integration import register as register_comparison
register_comparison(app,ROOT,e,storage,luna,predict,assemble,telemetry)
