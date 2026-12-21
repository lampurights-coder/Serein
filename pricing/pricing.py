import os,sqlite3,json,time,hashlib,threading,re,datetime
from contextlib import contextmanager
from pathlib import Path
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field
from rules import carname,eligible,partname,host,matches
from provider import search
from merchants import visit
ROOT=Path(__file__).resolve().parents[1]
DB=ROOT/'data/price-cache.sqlite3'
DAY=86400
LIMIT=4
app=FastAPI(title='Serein part pricing')
lock=threading.Lock()
@contextmanager
def db():
    c=sqlite3.connect(DB,timeout=6)
    try:
        with c:yield c
    finally:c.close()
with db() as c:
    c.executescript("""create table if not exists lookups (
        id integer primary key, k text, ts integer, result text);
        create index if not exists ix on lookups(k,ts);
        create table if not exists links(inspection text, part text, lookup integer,primary key(inspection,part,lookup));""")

def load_report(key):
    uri=(ROOT/'data/serein.sqlite3').as_uri()+'?mode=ro'
    c=sqlite3.connect(uri,uri=True)
    try:row=c.execute('select report from inspections where id=?',(key,)).fetchone()
    finally:c.close()
    if not row:raise HTTPException(404,'Unknown inspection')
    return json.loads(row[0])

def status():
    with db() as c:
        used=c.execute('select count(*) from lookups where ts>?',(time.time()-DAY,)).fetchone()[0]
    return dict(ready=True,searches_24h=used,limit=LIMIT,max_results=3,ttl_hours=24)

app.get('/health')(status)
class Price(BaseModel):
    inspection_id:str=Field(pattern=r'^[0-9a-f]{32}$')
    part:str=Field(min_length=2,max_length=60)
    car:str=Field(min_length=2,max_length=68)

def build(car,part,offers,urls,ts):
    valid=[o for o in offers if o['toman']]
    vals=sorted(o['toman'] for o in valid)
    state='unpriced'; estimate=None
    if vals:
        if len(vals)==1:
            state='single_listing';estimate=vals[0]
        elif vals[-1]>vals[0]*1.35:state='conflicting'
        else:
            from statistics import median
            estimate=round(median(vals));state='estimated'
    return dict(status=state,car=car,part_fa=part,currency='toman',estimate=estimate,
                offers=offers,links=[u for u in urls if not any(o['url']==u for o in offers)],
                checked_at=ts,expires_at=ts+DAY,scope='Replacement part only. Verify trim, availability and fit before purchase.')

def candidates(data,car,part):
    urls=[];seen=set()
    for item in data.get('results',[])[:3]:
        url=item.get('url','')
        site=host(url)
        if site and site not in seen and matches(item.get('title',''),car,part):
            seen.add(site);urls.append(url)
    return urls

def reserve(k):
    now=int(time.time())
    with db() as c:
        c.execute('begin immediate')
        old=c.execute('select id,ts,result from lookups where k=? and ts>? order by id desc limit 1',(k,now-DAY)).fetchone()
        if old:return *old,True
        if c.execute('select count(*) from lookups where ts>?',(now-DAY,)).fetchone()[0]>=LIMIT:
            raise HTTPException(429,'The 24-hour search limit is reached. Saved prices remain available.')
        i=c.execute('insert into lookups(k,ts) values(?,?)',(k,now)).lastrowid
        return i,now,None,False

def key(car,part):return car+'|'+part
def finish(i,result):
    with db() as c:c.execute('update lookups set result=? where id=?',(json.dumps(result),i))

@app.post('/quote')
def quote(q:Price):
    reason=eligible(load_report(q.inspection_id),q.part)
    if reason:raise HTTPException(422,reason)
    try:car=carname(q.car)
    except ValueError as e:raise HTTPException(422,str(e))
    part=partname(q.part)
    if not lock.acquire(False):raise HTTPException(409,'Price lookup in progress. Check history shortly.')
    try:
        i,ts,saved,cached=reserve(key(car,part))
        if cached:
            if not saved:raise HTTPException(409,'Previous search incomplete. No automatic retry.')
            result=json.loads(saved)
        else:
            try:
                data=search('خرید قیمت '+part+' '+car+' تومان')
                urls=candidates(data,car,part)
                result=build(car,part,visit(urls,car,part),urls,ts)
            except Exception:
                result=build(car,part,[],[],ts);result['status']='provider_unavailable'
            finish(i,result)
        with db() as c:c.execute('insert or ignore into links values (?,?,?)',(q.inspection_id,q.part,i))
        return dict(**result,cached=cached,part=q.part,inspection_id=q.inspection_id)
    finally:lock.release()

@app.get('/history/{iid}')
def history(iid:str):
    with db() as c:
        rows=c.execute('select part,result from links join lookups on lookup=id where inspection=? and result is not null order by id desc limit 25',(iid,)).fetchall()
    return [dict(**json.loads(data),part=part,cached=True,inspection_id=iid) for part,data in rows]
