import numpy as np
from io import BytesIO
from PIL import Image
from serein.rendering.panel_damage import panel_masks,overlay,color
from serein.matching.evidence import pack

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

def test_tiles_are_isolated_and_aligned():
    from serein.rendering.panel_damage import mask_tiles
    import base64
    scratch=np.zeros((100,100),bool)
    scratch[12:17,8:10]=True
    scratch[20:25,25:30]=True
    tiles=mask_tiles({'scratch':scratch,'dent':~scratch})
    assert len(tiles)==2
    for item,mask in zip(tiles,[scratch,~scratch]):
        tile=np.asarray(Image.open(BytesIO(base64.b64decode(item['png']))))
        x,y=item['left'],item['top']
        rebuilt=np.zeros_like(mask)
        rebuilt[y:y+tile.shape[0],x:x+tile.shape[1]]=tile[:,:,3]>0
        assert np.array_equal(rebuilt,mask)


def test_bumper_preview_excludes_corroborated_fender():
    from serein.matching.evidence import observations, pack, unpack
    from serein.rendering.layers import visible_panel

    bumper = np.zeros((40, 70), dtype=bool)
    bumper[20:35, 5:65] = True
    fender = np.zeros_like(bumper)
    fender[5:20, 50:65] = True
    oversized = pack(bumper | fender)
    sam = observations("parts_sam", [("front fender", .88, fender, (0, 0))], (70, 40))
    yolo = observations("parts_yolo", [("Left Fender", .85, fender, (0, 0))], (70, 40))
    assignment = dict(name="front_bumper", side="na")
    assert visible_panel(oversized, assignment, sam) == oversized
    assert np.array_equal(unpack(visible_panel(oversized, assignment, sam + yolo)), bumper)
