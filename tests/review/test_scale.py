import numpy as np

from serein.matching.evidence import pack,observations
from serein.matching.findings import build_findings
from .fixtures import two_doors


def test_scaled_crossing_defect_counts():
    parts,scratch = two_doors()
    scratch = scratch | np.roll(scratch,1,axis=0)

    def combos(transform):
        mask = transform(scratch)
        nodes = [dict(id=f"P{i}",name=n,side="unknown",mask=pack(transform(p)))
                 for i,(_,n,_,p) in enumerate(parts)]
        evidence = observations("damage_sam",[("scratch",.99,mask,(0,0))],mask.shape[::-1])
        return {(f["assignment"]["name"],f["damage_type"]) for f in build_findings(evidence,nodes)[0]}
    original = combos(lambda m:m)
    assert original
    for transform in (lambda m:m[::2,::2],lambda m:m.repeat(2,axis=0).repeat(2,axis=1)):
        resized=combos(transform)
        result=scale_counts([original,set()],[resized,set()])
        assert result==dict(matches=2,union=2,added=0,lost=0,both_empty=1,ratio=1.0)


def scale_counts(base,resized):
    matched=union=added=lost=empty=0
    for before,after in zip(base,resized,strict=True):
        matched+=len(before&after)
        union+=len(before|after)
        added+=len(after-before)
        lost+=len(before-after)
        empty+=not(before or after)
    return dict(matches=matched,union=union,added=added,lost=lost,both_empty=empty,ratio=matched/union if union else None)
