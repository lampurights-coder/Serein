import json,urllib.request as req,ssl
from pathlib import Path
KEY=Path.home()/'.config/serein/scrapegraph.key'
def search(q):
    if KEY.stat().st_mode&0o077:raise ValueError('key permissions')
    data=json.dumps(dict(query=q,numResults=3,allowedTypes=['text/html'])).encode()
    r=req.Request('https://v2-api.scrapegraphai.com/api/search',data,headers={'Content-Type':'application/json','SGAI-APIKEY':KEY.read_text().strip()})
    class NoRedirect(req.HTTPRedirectHandler):
        def redirect_request(self,*a,**kw):return None
    with req.build_opener(NoRedirect).open(r,timeout=65) as f:return json.load(f)
