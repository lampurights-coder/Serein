import io

from PIL import Image
import numpy as np
import pytest

from serein.matching.evidence import observations, pack
from serein.rendering.source_comparison import comparison_regions, render_source_comparison

FRAME = (64, 48)


def region(x, y, width, height):
    mask = np.zeros(FRAME[::-1], dtype=bool)
    mask[y:y+height, x:x+width] = True
    return mask


def make_snapshot(sam=None, swin=None, swin_label="dent", with_panel=True):
    evidence = []
    for role, mask, label in [("damage_sam", sam, "dent"), ("swin", swin, swin_label)]:
        if mask is not None:
            evidence.extend(observations(role, [(label, .9, mask, (0, 0))], FRAME))
    panel = region(5, 5, 52, 36)
    parts = [dict(id="P1", name="front_fender", side="left", evidence_ids=[])] if with_panel else []
    return dict(evidence=evidence, local={"parts": parts}, part_masks={"P1": pack(panel)} if with_panel else {})


@pytest.mark.parametrize("swin_label", ["dent", "missing part"])
def test_shared_and_swin_remainder_are_disjoint_and_labeled(swin_label):
    sam, swin = region(10, 8, 24, 18), region(17, 8, 24, 18)
    shared, only, notes = comparison_regions(make_snapshot(sam, swin, swin_label), FRAME, .30)
    assert np.array_equal(shared, sam & swin)
    assert np.array_equal(only, swin & ~sam)
    assert np.array_equal(shared | only, swin)
    assert not (shared & only).any()
    assert all(row.panel == "left front fender" for row in notes)
    assert {row.damage for row in notes} == {"dent", swin_label}


@pytest.mark.parametrize("sam,swin", [
    (region(8, 10, 8, 8), None),
    (None, region(20, 10, 8, 8)),
    (region(8, 10, 8, 8), region(20, 10, 8, 8)),
])
def test_disjoint_or_missing_source_never_creates_shared_pixels(sam, swin):
    shared, only, notes = comparison_regions(make_snapshot(sam, swin, with_panel=False), FRAME, .30)
    assert not shared.any()
    if swin is None:
        assert not only.any() and not notes
    else:
        assert np.array_equal(only, swin)
        assert notes[0].panel == "Unassigned"


def test_tiny_disconnected_component_is_not_shown():
    swin = region(10, 10, 24, 22)
    swin[44, 61] = True
    _, only, _ = comparison_regions(make_snapshot(swin=swin), FRAME, .30)
    assert not only[44, 61]
    assert only.sum() == 24*22


def test_legacy_snapshot_without_evidence_renders_empty_comparison():
    raw = io.BytesIO()
    Image.new("RGB", FRAME).save(raw, format="PNG")
    result = render_source_comparison(raw.getvalue(), {"local": {"parts": []}}, .30)
    output = Image.open(io.BytesIO(result))
    assert output.format == "PNG" and output.height > FRAME[1]


def test_mismatched_coordinate_frames_are_rejected():
    with pytest.raises(ValueError, match="upright photo"):
        comparison_regions(make_snapshot(swin=region(20, 10, 8, 8)), (48, 64), .30)


def local_report(sam=None, vacancy=None, extra=None, hood=False):
    import json
    from serein.matching.snapshot import build, read_report
    from serein.matching.evidence import unpack

    image = Image.new("RGB", FRAME)
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    parts = [(0, "front fender", .91, region(0, 0, 64, 48))]
    if hood:
        parts = [(0, "hood", .95, region(0, 0, 42, 48)),
                 (1, "front fender", .91, region(42, 0, 22, 48))]
    damage = {}
    for role, mask, name, score in [("damage_sam", sam, "dent", .31),
                                   ("swin", vacancy, "missing part", .17),
                                   ("swin", extra, "paint damage", .45)]:
        if mask is not None:
            detection = dict(damage=name, score=score, box_xywh=[0, 0, *FRAME])
            damage.setdefault(role, []).append((detection, mask))
    snap, _ = build(image, ({"parts_sam": parts}, parts, damage), stream.getvalue(), 0)
    snap["source_split"] = 1  # replay a record created during the old experiment
    report, _ = read_report(json.dumps(snap))
    rows = report["local"]["findings"]
    assert set(report["layers"]) == {r["id"] for r in rows}
    assert all(not r["assignment"]["part_id"] for r in rows if r["damage_type"] == "missing part")
    return {r["damage_type"]: unpack(report["layers"][r["id"]]["damage"]) for r in rows}


def test_subtract_only_from_vacancy_at_existing_confidences():
    sam, vacancy, paint = region(5, 8, 25, 20), region(17, 8, 25, 20), region(38, 8, 14, 20)
    masks = local_report(sam, vacancy, paint)
    assert np.array_equal(masks["dent"], sam)
    assert np.array_equal(masks["paint damage"], paint)
    assert np.array_equal(masks["missing part"], vacancy & ~(sam | paint))


def test_disjoint_single_source_and_fully_covered_vacancies():
    dent, vacancy = region(4, 7, 20, 20), region(30, 7, 20, 20)
    assert np.array_equal(local_report(dent)["dent"], dent)
    assert np.array_equal(local_report(None, vacancy)["missing part"], vacancy)
    assert np.array_equal(local_report(dent, vacancy)["missing part"], vacancy)
    assert set(local_report(dent, dent)) == {"dent"}


def test_broad_vacancy_beyond_visible_hood_is_mask_only():
    dent, vacancy = region(10, 10, 20, 20), region(4, 4, 50, 36)
    assert np.array_equal(local_report(dent, vacancy, hood=True)["missing part"], vacancy & ~dent)
    assert not local_report(None, dent, hood=True)
