"""Move active artifacts on one filesystem. Retain old pathname via symlink, verify inodes."""
from pathlib import Path
import os,json
root=Path('/home/talie/arshia/Serein')
folder=root/'models'
exports=folder.resolve().parents[1]
w=exports/'sam3-parts-trt-opt-20261215/prompt-batch-mld53g7w'
api=w/'parts-api'
paths={
'parts':(w.parent/'optimized',['v5.plan','pixel1.plan','projection.pt','parts-text.pt']),
'parts-batch7':(w/'7',['detector.plan']),
'sam-damage':((api/'damage_engine').resolve(),['v5.plan','detector.plan','pixel1.plan','projection.pt','parts-text.pt']),
'swin':(exports/'mask2former-swinl-car-damage/int8-v1',['swin'+s+'.plan' for s in ['800x1088','768x1344','800x1216','1088x800','1216x800']]),
'filters':(api,['view16.plan','tilt16.plan','clip16.plan','vehicle_labels.npz']),
'yolo':(w/'fusion-int8-scqtxkxi',['selective.plan'])}
table=[]
for group,(old,files) in paths.items():
    (folder/group).mkdir(exist_ok=True)
    for fn in files:
        a=old/fn
        b=(folder/group/fn).absolute()
        assert a.is_file() and a.stat().st_dev==folder.stat().st_dev,a
        assert (not b.exists() and not a.is_symlink()) or (b.is_file() and a.samefile(b)),a
        table.append(dict(old=str(a),new=str(b),bytes=a.stat().st_size,inode=a.stat().st_ino))
(root/'models/manifest.json').write_text(json.dumps(table,indent=2))
for r in table:
    a,b=Path(r['old']),Path(r['new'])
    if not b.exists():os.link(a,b)
    if not a.is_symlink():
        tmp=a.with_name(a.name+'.serein-link')
        tmp.symlink_to(b)
        assert a.samefile(tmp)
        tmp.replace(a)
    assert a.samefile(b) and a.is_symlink() and a.stat().st_ino==r['inode']
print(len(table),sum(r['bytes'] for r in table),'bytes, all original inodes')