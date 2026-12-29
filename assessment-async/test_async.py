"""Load test using five real archives. Never enables live requests."""
import asyncio, time, json, re
from pathlib import Path
import httpx

photos = {
    "075365.jpg":"ebe4a69820a34e28a957427244f2d722",
    "074075.jpg":"0603e63de4994ccab6609c1a165437f4",
    "074684.jpg":"0f3d6fb5adf748f4a3fb55797d87835e",
    "076054.jpg":"4e173c78e7994017a39139ee5a3f86e3",
    "037013.jpg":"a4c8deb7b8324fdb98baeb9c8b525831",
}

async def wave(client, fault):
    start=time.monotonic()
    async def submit(name, fail=False):
        path="2026/12/29/"+photos[name]
        r=await client.post("/assess",json={"inspection":path,"fail_test":fail,"token_test":fault and name=="074684.jpg"})
        seconds=round(time.monotonic()-start,3)
        print(name,r.status_code,seconds,flush=True)
        body=r.json()
        assert body["inspection"]==path
        if fail or (fault and name=="074684.jpg"):
            assert body["fallback"]==("provider_unavailable" if fail else "token_limit")
            assert body["decision_source"]=="local" and body["recommendations"]
        else:
            assert "fallback" not in body
        assert r.status_code==200 and body["reference"].endswith(path+"/image.png"),body.get("error")
        assert body["mode"]=="test" and len(body["receipts"])==2-int(fail)
        saved=Path.home()/".local/share/serein-async"/(body["result_id"]+".json")
        assert json.loads(saved.read_text())==body
        return body["result_id"]
    work=asyncio.gather(*(submit(name,fault and name=="074075.jpg") for name in photos))
    peak=upstream=0
    while not work.done():
        await asyncio.sleep(.05)
        text=(await client.get("/metrics")).text
        def gauge(key):
            return int(re.search('assessment_'+key+'{mode="test"} ([0-9]+)',text)[1])
        peak=max(peak,gauge("in_flight"))
        upstream=max(upstream,gauge("provider_in_flight"))
        if fault and peak==5 and upstream>=2:
            dup=await client.post("/assess",json={"inspection":"2026/12/29/"+photos["075365.jpg"]})
            assert dup.status_code==409
            print("duplicate",dup.status_code)
            break
    results=await work
    print("Peak concurrent requests",peak,"simultaneous provider calls observed",upstream,"elapsed",round(time.monotonic()-start,3))
    assert len(set(filter(None,results)))==5
    assert peak==5
    if not fault:
        assert upstream==10

async def main():
    async with httpx.AsyncClient(base_url="http://127.0.0.1:8777",timeout=110,trust_env=False) as client:
        await wave(client,False)
        await wave(client,True)

if __name__=="__main__":
    asyncio.run(main())
