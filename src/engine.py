"""Local-only SAM 3.1 service for the viewpoint-aware parts engine."""
from contextlib import asynccontextmanager
from pathlib import Path
import sys, time, io, base64, asyncio, logging
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import torch

HERE = Path('/talie-hdd/00/tasks/ardalan/exports/sam3-parts-trt-opt-20261215/prompt-batch-mld53g7w/parts-api')
import native
sys.path.insert(0, str(HERE.parent.parent / "optimized"))
from car_parts import CarParts

MAX = 16 * 1024 * 1024
pool = ThreadPoolExecutor(max_workers=1)
lock = asyncio.Lock()
model = None
palette = "ff79bc 416aff 23cee8 ffb929 9dd946 ff365f 00d5a3 fffff4 ffe52e a272ff 51d75b f77e32 cd70ff 228bee 8b82ff f97296 22b3ce d2d8ec 17cf96 ff7430 c274fa".split()

def setup():
    global model, resident, orientation, gate
    gate=init_gate()
    orientation=init_orientation()
    torch.set_num_threads(6)
    from routing import Router
    model = Router()
    assert model.batch_size == 7 and len(model.prompts) == 21
    model.predict(Image.new('RGB', (640,480)), .30)
    torch.cuda.synchronize()
    sys.path.insert(0,str(HERE.parent / 'fusion-int8-scqtxkxi'))
    from resident_fast import Resident
    resident=Resident(model,FUSION,ORIGINAL_SHA,engine='selective')
    from damage_runtime import SwinSpecialist, Damage
    resident.swin=SwinSpecialist()
    resident.damage=Damage()
    sample = FUSION.parent / "images" / "010952.jpg"
    if sample.is_file():
        resident.predict(sample.read_bytes(),.30,.30,0)
    return torch.cuda.get_device_name(0)

@asynccontextmanager
async def lifespan(app):
    app.state.gpu = await asyncio.get_running_loop().run_in_executor(pool, setup)
    yield
    pool.shutdown()

app = FastAPI(title="Serein",version="1.0", lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["192.168.10.10","127.0.0.1","localhost"])

@app.middleware("http")
async def guard(request: Request, call_next):
    if not request.client or request.client.host not in {"192.168.20.16","192.168.10.10","127.0.0.1"}:
        return JSONResponse({"detail":"Private service"},403)
    if request.method == "POST":
        origin = request.headers.get("origin")
        if origin and origin != "http://" + request.headers.get("host",""):
            return JSONResponse({"detail":"Use the local upload page."},403)
        n = request.headers.get("content-length","")
        if not n.isdigit() or len(n)>10 or int(n)>MAX+65536 or "transfer-encoding" in request.headers:
            return JSONResponse({"detail":"Send an image up to 16 MiB with a content length."},413)
    res = await call_next(request)
    res.headers["Cache-Control"]="no-store"
    res.headers["X-Content-Type-Options"]="nosniff"
    res.headers["X-Frame-Options"]="DENY"
    return res

@app.get("/parts",include_in_schema=False)
def home():
    return FileResponse(HERE/'index.html')

@app.get("/legacy-health",include_in_schema=False)
async def health():
    return {"ready": True,"vehicle_filter":"MobileCLIP-S0 TRT FP16","orientation":"TinyLens TRT FP16", "gpu":app.state.gpu,"prompts":model.prompts,"batch":7,"damage":resident.swin.model_name,"damage_models":{"swin":resident.swin.model_name,"sam":resident.damage.model_name},"sam_damage_prompts":resident.damage.net.prompts,"damage_prompts":resident.swin.net.prompts,"swin_prompts":resident.swin.net.prompts,"viewpoint":"AutoInspect ResNet18 TRT FP16","fusion":"resident","yolo":"YOLO26x INT8","yolo_classes":len(resident.yolo.names)}

def segment(data, threshold, rotation):
    img=data
    if rotation:
        img = img.transpose({90:Image.Transpose.ROTATE_270,180:Image.Transpose.ROTATE_180,270:Image.Transpose.ROTATE_90}[rotation])
    img.thumbnail((1600,1600),Image.Resampling.LANCZOS)
    torch.cuda.synchronize()
    t=time.perf_counter()
    preds=model.predict(img,threshold)
    torch.cuda.synchronize()
    latency=round((time.perf_counter()-t)*1000,1)
    detections=[]
    for idx,(name,(boxes,scores,masks)) in enumerate(preds.items()):
        for box,score,m in zip(boxes.tolist(),scores.tolist(),masks[:,0].numpy()):
            rows=np.flatnonzero(m.any(1))
            cols=np.flatnonzero(m.any(0))
            x,y,w,h=0,0,0,0
            if rows.size:
                x,y=int(cols[0]),int(rows[0])
                w,h=int(cols[-1])+1-x,int(rows[-1])+1-y
            crop=m[y:y+h,x:x+w]
            packed=base64.b64encode(np.packbits(crop,axis=None).tobytes()).decode("ascii")
            detections.append(dict(label=name,score=score,box=box,color=palette[idx],rect=[x,y,w,h],area=int(crop.sum()),mask=packed))
    detections.sort(key=lambda d:-d['score'])
    return dict(width=img.width,height=img.height,rotation=rotation,threshold=threshold,latency_ms=latency,
                mask_format="Base64 packed bits, row-major MSB first, cropped to rect [x,y,width,height]",detections=detections)

@app.post("/predict")
async def predict(file:UploadFile=File(...), threshold:float=Form(.30,ge=.10,le=1.0), rotation:int=Form(-1,description="Auto (-1) or explicit clockwise degrees after EXIF"),adaptive:str=Form("balanced"),force:bool=Form(False,description="Bypass the car filter for a close-up")):
    """Upload a JPEG, PNG or WebP. Auto by default, explicit clockwise rotation after EXIF. Returns pixel boxes and binary masks."""
    if rotation not in (-1,0,90,180,270):
        raise HTTPException(422,"Rotation must be -1, 0, 90, 180 or 270.")
    if lock.locked():
        raise HTTPException(429,"The GPU is busy. Try again in a moment.")
    async with lock:
        data=await file.read(MAX+1)
        if len(data)>MAX: raise HTTPException(413,"Maximum upload is 16 MiB.")
        try:
            return await asyncio.get_running_loop().run_in_executor(pool,orient_and_run,segment,data,rotation,force,adaptive,threshold)
        except HTTPException:
            raise
        except Exception:
            logging.exception("Prediction failed")
            raise HTTPException(500,"Prediction failed. Try a smaller photo or higher confidence.")

# The original command owns inference, fusion, preservation checks, and rendering.
import hashlib, json, os, signal, subprocess, tempfile

FUSION = Path("/home/talie/arshia/fusion-car-epoch6-dislocation-inference/fuse_yolo_sam_sided.py")
ORIGINAL_SHA = "0c05db92903584037d4964c75ca6121f3c06da47448ae2595f3925234849526f"

def bundle(stem):
    return {"report":json.loads(stem.with_suffix(".json").read_bytes()),
            "comparison_jpeg":base64.b64encode(stem.with_suffix(".jpg").read_bytes()).decode("ascii")}

@app.get("/fusion", include_in_schema=False)
def fusion_page():
    return FileResponse(HERE/"fusion.html")

@app.get("/fusion/condition-example",include_in_schema=False)
def condition_example():
    return FileResponse(HERE/'condition-sample.json', media_type='application/json')

@app.get("/fusion/example")
def example():
    return bundle(FUSION.parent / "fusion-sided-sam030-yolo030-five" / "010952")

def run_original(data, sam_conf, yolo_conf, rotation):
    if hashlib.sha256(FUSION.read_bytes()).hexdigest()!=ORIGINAL_SHA:
        raise HTTPException(503,"The original fusion source has changed. Verify it before running.")
    with tempfile.TemporaryDirectory(prefix="upload-",dir=HERE) as td:
        work=Path(td)
        image=work/"input.png"
        try:
            with Image.open(io.BytesIO(data),formats=["JPEG","PNG","WEBP"]) as src:
                if src.width*src.height>24000000 or min(src.size)<16 or max(src.size)>12000 or max(src.size)>8*min(src.size):
                    raise HTTPException(422,"Choose a vehicle photo under 24 MP and within an 8:1 aspect ratio.")
                im=ImageOps.exif_transpose(src).convert("RGB")
                if rotation:
                    im=im.transpose({90:Image.Transpose.ROTATE_270,180:Image.Transpose.ROTATE_180,270:Image.Transpose.ROTATE_90}[rotation])
                im.thumbnail((2048,2048),Image.Resampling.LANCZOS)
                im.save(image,compress_level=1)
        except (OSError,ValueError,SyntaxError,Image.DecompressionBombError,UnidentifiedImageError):
            raise HTTPException(422,"Choose a valid JPEG, PNG or WebP photo.")
        if torch.cuda.mem_get_info()[0] < 8*1024**3:
            raise HTTPException(503,"GPU memory is busy. Try again later.")
        env=dict(os.environ,PYTHONPATH="/home/talie/arshia/sam3:/home/talie/.local/lib/python3.12/site-packages",
                 PYTHONDONTWRITEBYTECODE="1",TMPDIR=td,YOLO_OFFLINE="true",YOLO_AUTOINSTALL="false",HF_HUB_OFFLINE="1")
        args=[sys.executable,"-Bu",str(FUSION),"--out",td,"--sam-conf",str(sam_conf),"--yolo-conf",str(yolo_conf),str(image)]
        start=time.perf_counter()
        process=subprocess.Popen(args,cwd=td,env=env,start_new_session=True,stdin=subprocess.DEVNULL)
        try:
            rc=process.wait(timeout=180)
        except subprocess.TimeoutExpired:
            try: os.killpg(process.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            process.wait()
            raise HTTPException(504,"Fusion exceeded three minutes. Try a smaller photo.")
        if rc:
            raise HTTPException(500,"The original fusion run failed. Check the GPU and service log.")
        return {**bundle(work/"input"),"elapsed_s":round(time.perf_counter()-start,2),
                "sam_conf":sam_conf,"yolo_conf":yolo_conf,"rotation":rotation,
                "input_size":im.size,"script_sha256":ORIGINAL_SHA}

@app.post("/predict/fusion")
async def predict_fusion(luna:bool=Form(False),damage_model:str=Form("swin",pattern="^(swin|sam|both)$"),mode:str=Form("resident"),damage:bool=Form(True),damage_conf:float=Form(.30,ge=.1,le=1),rules:bool=Form(True),file:UploadFile=File(...),sam_conf:float=Form(.30,ge=.1,le=1),
                         yolo_conf:float=Form(.30,ge=.1,le=1),rotation:int=Form(-1,description="Auto (-1) or explicit clockwise degrees after EXIF"),adaptive:str=Form("balanced"),force:bool=Form(False,description="Bypass the car filter for a close-up")):
    """Use mode resident for both TensorRT engines, or original for the checkpoint script. Returns its three-panel JPEG (base64) and decision report."""
    if rotation not in (-1,0,90,180,270):
        raise HTTPException(422,"Invalid rotation.")
    if lock.locked():
        raise HTTPException(429,"Another image is running. Please try again shortly.")
    async with lock:
        data=await file.read(MAX+1)
        if len(data)>MAX: raise HTTPException(413,"Maximum upload is 16 MiB.")
        if mode not in ("resident","original"):
            raise HTTPException(422,"Choose resident or original.")
        from functools import partial
        if luna and (mode!='resident' or not damage or damage_model!='both'):
            raise HTTPException(422,'Luna requires both damage engines in Fast mode.')
        runner=partial(resident.predict,rules=rules,damage=damage,damage_conf=damage_conf,damage_model=damage_model) if mode=="resident" else run_original
        try:
            result=await asyncio.get_running_loop().run_in_executor(pool,orient_and_run,runner,data,rotation,force,adaptive,sam_conf,yolo_conf)
        except HTTPException:
            raise
        except Exception:
            logging.exception("Fusion failed")
            raise HTTPException(500,"Fusion failed. Try a smaller photo or a higher threshold.")

    from car_report import complete
    return await asyncio.to_thread(complete,result,luna)

import onnxruntime as ort

def init_orientation():
    from small_engine import SmallEngine
    return SmallEngine('tilt16')

from clip_filter import VehicleFilter
def init_gate():
    return VehicleFilter()

def screen(img):
    result=gate.check(img)
    if result['noncar']:
        raise HTTPException(422,detail=dict(code='non_car',message=f"MobileCLIP classified this image as {result['label']}. Segmentation was skipped. Choose Process anyway if this is a car photo.",**result))
    return result

def orient_and_run(runner,data,requested,force,adaptive,*settings):
    started=time.perf_counter()
    angle=requested
    confidence=None
    gate_result=dict(status='bypassed')
    if requested==-1 or not force or runner!=run_original:
        try:
            with Image.open(io.BytesIO(data),formats=['JPEG','PNG','WEBP']) as src:
                if src.width*src.height>24000000 or max(src.size)>12000 or min(src.size)<16:
                    raise HTTPException(422,"Choose a photo up to 24 megapixels with sides between 16 and 12,000 pixels.")
                img=native.decode(src,data)
            if not force:gate_result=screen(img)
            if requested==-1:
                scale=224/max(img.size)
                thumb=img.resize(tuple(max(1,round(d*scale)) for d in img.size),Image.Resampling.BICUBIC)
                square=Image.new('RGB',(224,224),(128,128,128))
                square.paste(thumb,((224-thumb.width)//2,(224-thumb.height)//2))
                x=(np.asarray(square,np.float32)/255).transpose(2,0,1)[None]
                probs=orientation.run(None,{'pixel_values':x})[0][0]
                # Network output describes clockwise tilt. Our API takes clockwise correction.
                angle=(-90*int(probs.argmax()))%360
                confidence=float(probs.max())
        except (OSError,ValueError,SyntaxError,Image.DecompressionBombError,UnidentifiedImageError):
            raise HTTPException(422,"Choose a valid JPEG, PNG or WebP photo.")
    ms=round((time.perf_counter()-started)*1000,2)
    if adaptive not in ('off','balanced','speed'):raise HTTPException(422,'Choose off, balanced, or speed.')
    model.enabled=adaptive if adaptive!='off' and runner!=run_original else False
    model.closeup=force
    obj=runner(data if runner==run_original else img,*settings,angle)
    if runner!=run_original:obj['viewpoint']=model.last.copy()
    obj.update(vehicle_filter=gate_result,rotation=angle,auto_rotated=requested==-1,orientation_confidence=confidence,orientation_ms=round(max(0,ms-gate_result.get("ms",0)),2))
    if 'timings_ms' in obj:
        obj['timings_ms'].update(vehicle_filter=gate_result.get("ms",0),orientation=obj["orientation_ms"],total=round((time.perf_counter()-started)*1000,2))
    if 'elapsed_s' in obj:obj['elapsed_s']=round(time.perf_counter()-started,3)
    return obj
