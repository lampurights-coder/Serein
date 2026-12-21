import numpy as np
from io import BytesIO
from PIL import Image
from src.review.panel_damage import panel_masks,overlay,color
from src.review.evidence import pack

def test_masks_by_panel_and_damage():
    panel=np.ones((30,100),bool)
    panel[:,90:]=False
    rows=[]
    layers={}
    for fid,pid,label,x in [('1','a','scratch',5),('2','a','scratch',40),
                            ('3','a','dent',40),('4','b','scratch',70)]:
        mask=np.zeros_like(panel)
        mask[:,x:x+18]=True
        rows.append(dict(id=fid,damage_type=label,assignment=dict(part_id=pid,name='front_fender')))
        layers[fid]=dict(part=pack(panel),intersection=pack(mask))
    part,masks=panel_masks(dict(local=dict(findings=rows),layers=layers),'a')
    assert masks['scratch'].sum()==36*30 and not masks['scratch'][:,70:].any()
    buf=BytesIO()
    Image.new("RGB",(100,30)).save(buf,format='PNG')
    data=overlay(buf.getvalue(),part,masks)
    rgb=np.asarray(Image.open(BytesIO(data)))
    assert len(set(map(tuple,rgb[0,40:58])))==2
    single=np.asarray(Image.open(BytesIO(overlay(buf.getvalue(),part,masks,'dent'))))
    assert not single[10,10].any() and single[10,45].any()
    assert color('scratch')!=color('dent')
