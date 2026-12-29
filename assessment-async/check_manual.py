"""Exercise the two editors against a temporary MinIO inspection. No inference."""
import io
import json
import pathlib
import sys
import uuid

import httpx
from playwright.sync_api import sync_playwright

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]/"assment-damage-persentage"))
import assess as engine

uid = uuid.uuid4().hex
inspection = "2000/01/01/" + uid
client, bucket, prefix = engine.archive_client(inspection)
temp = []
api = "http://127.0.0.1:8777"
ui = "http://127.0.0.1:8776"
folder = engine.HERE/"state"/uid
assert not folder.exists()
assert not list(client.list_objects(bucket,prefix=prefix))
def put(key, content, mime):
    client.put_object(bucket, prefix+key, io.BytesIO(content), len(content), content_type=mime)
    temp.append(prefix+key)

try:
    buf = io.BytesIO()
    engine.Image.new("RGB",(128,96)).save(buf,format="PNG")
    put("image.png",buf.getvalue(),"image/png")
    finding = dict(label="missing part",part=None,segment=[[y,10,50] for y in range(10,50)])
    put("damage/F1.json",json.dumps(finding).encode(),"application/json")
    payload = dict(inspection=inspection,finding_id="F1",expected_names=[],names=["invented"])
    assert httpx.put(api+"/missing-components",json=payload).status_code==422
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--no-sandbox"])
        page = browser.new_page()
        page.set_default_timeout(10000)
        page.on("pageerror",lambda e:print(str(e)))
        page.goto(api+"/missing?inspection="+inspection)
        for name in ("grille","fog lamp"):
            page.locator('#choices input[value="'+name+'"]').check()
        page.locator("#save").click()
        page.wait_for_function("document.querySelector('#message').textContent.startsWith('Saved')")
        page.reload()
        page.locator("#choices input").first.wait_for()
        assert page.locator("#choices input:checked").count()==2
        assert httpx.put(api+"/missing-components",json=dict(payload,names=["hood"])).status_code==409
        print("Container save and reload, unsupported name and stale overwrite checks passed")
        page.goto(ui+"/#"+uid)
        page.locator("#rows button").first.click()
        assert page.locator("#nameChoices input:checked").count()==2
        page.locator('#nameChoices input[value="fog lamp"]').uncheck()
        page.locator("#saveMissing").click()
        page.wait_for_function("document.querySelector('#notice').textContent.includes('Saved missing')")
        browser.close()
    reply=httpx.get(api+"/missing-components",params=dict(inspection=inspection)).json()
    assert reply["findings"]==[dict(finding_id="F1",missing_parts=["grille"])]
    _,_,parts,damage=engine.load_archive(inspection)
    assert not parts and damage=={"F1":dict(finding,missing_parts=["grille"])}
    print("Dashboard to container to MinIO passed. Region unchanged.")
finally:
    for key in temp:
        client.remove_object(bucket,key)
    lock=folder/"assessment.lock"
    if lock.exists():
        lock.unlink()
    if folder.exists():
        folder.rmdir()
    httpx.get(ui+"/inspections",timeout=12)
    assert not list(client.list_objects(bucket,prefix=prefix))
    print("Temporary inspection removed")
