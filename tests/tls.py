import ssl, time, http.client
from concurrent.futures import ThreadPoolExecutor
def probe(mode):
 ctx=ssl.create_default_context()
 if mode!=0:ctx.maximum_version=ssl.TLSVersion.TLSv1_2
 if mode in (1,3):ctx.set_alpn_protocols(['http/1.1'])
 if mode==3:ctx.set_ciphers('ECDHE+AESGCM')
 t=time.perf_counter()
 try:
  h=http.client.HTTPSConnection('api.openai.com',context=ctx,timeout=18)
  h.request('GET','/v1/models'); r=h.getresponse()
  print(mode,r.status,h.sock.version(),round(time.perf_counter()-t,1))
  h.close()
 except Exception as e:print(mode,type(e).__name__)
with ThreadPoolExecutor(5) as t:list(t.map(probe,[0,1,2,3,1]))