"""Mask agreement on upright image pixels. Store only cropped masks during inference."""

import base64
import time
import numpy as np
from yolo_runtime import cv2
from serein.matching.parts import agreement_family, compatible_side, part_family

THRESHOLD = 0.30

ALIAS = {"glass shatter": "broken glass", "lamp broken": "broken lamp"}
COLORS = {"High": (251, 78, 63), "Medium": (255, 187, 38)}


def iou(a, b):
    p, m = a
    q, n = b
    x, y, w, h = p["box_xywh"]
    u, v, s, t = q["box_xywh"]
    l, r = max(x, u), min(x + w, u + s)
    top, end = max(y, v), min(y + h, v + t)
    if l >= r or top >= end:
        return 0.0
    count = count_overlap(m[top - y : end - y, l - x : r - x], n[top - v : end - v, l - u : r - u])
    return count / (p["area"] + q["area"] - count)


def damage_key(label):
    label = ALIAS.get(label, label)
    return "broken lamp" if label in {"broken headlight", "broken taillight"} else label


def confirmed_links(items, peers):
    """Require the same damage on the same light or front windshield only."""
    for row, mask in items:
        if row["damage"] == "missing part":
            yield dict(row, parts=[]), mask
            continue
        keep = []
        for link in row["parts"]:
            name = link["part"]
            family = agreement_family(name)
            if family is None or any(
                damage_key(peer["damage"]) == damage_key(row["damage"])
                and any(agreement_family(p["part"]) == family
                        and compatible_side(part_family(name)[1], part_family(p["part"])[1])
                        for p in peer["parts"])
                and iou((row, mask), (peer, region)) >= THRESHOLD
                for peer, region in peers
            ):
                keep.append(link)
        if keep or not row["parts"]:
            yield dict(row, parts=keep), mask


def group(a, b):
    a, b = list(confirmed_links(a, b)), list(confirmed_links(b, a))
    # A connected group protects every region with a qualifying cross-model match.
    items = a + b
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    links = []
    for i, x in enumerate(a):
        for j, y in enumerate(b, len(a)):
            # A vacancy must not inherit a neighboring defect's part in a group.
            if (x[0]["damage"] == "missing part") != (y[0]["damage"] == "missing part"):
                continue
            overlap = iou(x, y)
            if overlap >= THRESHOLD:
                parent[find(j)] = find(i)
                links.append((i, j, overlap))
    clusters = {}
    for i in range(len(items)):
        clusters.setdefault(find(i), []).append(i)
    results = []
    for ids in sorted(clusters.values(), key=lambda ids: -len(ids)):
        rows = [items[i][0] for i in ids]
        pairs = [
            dict(swin=items[i][0]["id"], sam=items[j][0]["id"], iou=round(z, 5))
            for i, j, z in links
            if i in ids
        ]
        hits = {}
        for row in rows:
            for part in row["parts"]:
                name = part["part"]
                hits[name] = hits.get(name, 0) + part["fraction"]
        parts = sorted(hits, key=hits.get, reverse=True) or ["Unassigned"]
        labels = list(dict.fromkeys(ALIAS.get(row["damage"], row["damage"]) for row in rows))
        sources = [("Swin" if i < len(a) else "SAM") + " #" + str(items[i][0]["id"]) for i in ids]
        info = dict(
            id=len(results) + 1,
            level="High" if pairs else "Medium",
            parts=parts,
            damage=labels,
            part=parts[0],
            label=" or ".join(labels),
            sources=sources,
            matches=pairs,
            decision="keep",
        )
        results.append((info, [items[i] for i in ids]))
    return results


def encode(rgb):
    ok, buf = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 91])
    if not ok:
        raise ValueError()
    return base64.b64encode(buf).decode("ascii")


def anchor(m):
    # Put the leader on a mask pixel near its centroid even for hollow masks.
    y, x = np.where(m)
    k = np.argmin((x - x.mean()) ** 2 + (y - y.mean()) ** 2)
    return int(x[k]), int(y[k])


def draw(base, groups, part_masks, scale):
    rgb = base.copy()
    h, w = rgb.shape[:2]
    dark = (10, 29, 44)
    teal = (96, 235, 221)
    used = []
    aa = cv2.LINE_AA

    def place(point, tw, th, dist):
        x, y = point
        best = None
        for r in [dist, dist + 36, dist + 85, dist + 150, dist + 240]:
            for dx, dy in [(1, -1), (-1, -1), (1, 1), (-1, 1), (0, 1), (0, -1), (1, 0), (-1, 0)]:
                l = max(1, min(w - tw - 2, x + dx * r - tw // 2))
                t = max(1, min(h - th - 2, y + dy * r - th // 2))
                cost = sum(
                    max(0, min(l + tw + 4, c) - max(l - 4, a))
                    * max(0, min(t + th + 4, d) - max(t - 4, b))
                    for a, b, c, d in used
                )
                score = cost * 1000 + (l + tw // 2 - x) ** 2 + (t + th // 2 - y) ** 2
                if best is None or score < best[0]:
                    best = (score, l, t)
        _, l, t = best
        used.append((l, t, l + tw, t + th))
        target = (l + tw // 2, t + th // 2)
        return l, t, target

    def leader(pt, target, col):
        cv2.line(rgb, pt, target, dark, 3, aa)
        cv2.line(rgb, pt, target, col, 1, aa)
        cv2.circle(rgb, pt, 3, col, -1, aa)

    active = {p for row, _ in groups for p in row["parts"]}
    labels = []
    for label, m in part_masks:
        if label not in active:
            continue
        cnt = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(rgb, cnt, -1, teal, 1, aa)
        if m.any():
            labels.append((label, anchor(m)))
    numbers = []
    for row, members in reversed(groups):
        col = COLORS[row["level"]]
        for src, crop in members:
            x, y, cw, ch = src["box_xywh"]
            l, t = round(x * scale), round(y * scale)
            rw = min(w - l, max(1, round(cw * scale)))
            rh = min(h - t, max(1, round(ch * scale)))
            if min(rw, rh) <= 0:
                continue
            m = cv2.resize(crop.astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST)
            roi = rgb[t : t + rh, l : l + rw]
            sel = m > 0
            roi[sel] = roi[sel] * 0.56 + np.array(col) * 0.44
            cv2.drawContours(
                roi, cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, col, 2, aa
            )
        src, crop = max(members, key=lambda pair: pair[0]["area"])
        x, y = src["box_xywh"][:2]
        u, v = anchor(crop)
        pt = (round((x + u) * scale), round((y + v) * scale))
        target = place(pt, 32, 32, 32)[2]
        numbers.append((pt, target, col, str(row["id"])))
    names = []
    for label, pt in labels:
        size = cv2.getTextSize(label, 0, 0.48, 1)[0][0] + 16
        l, t, target = place(pt, size, 25, 62)
        names.append((l, t, size, label))
        leader(pt, target, teal)
    for pt, target, col, num in numbers:
        leader(pt, target, col)
    for l, t, size, label in names:
        cv2.rectangle(rgb, (l, t), (l + size, t + 25), dark, -1)
        cv2.putText(rgb, label, (l + 8, t + 17), 0, 0.48, teal, 1, aa)
    for pt, (x, y), col, num in numbers:
        cv2.circle(rgb, (x, y), 15, dark, -1, aa)
        cv2.circle(rgb, (x, y), 14, col, 2, aa)
        tw = cv2.getTextSize(num, 0, 0.51, 1)[0][0]
        cv2.putText(rgb, num, (x - tw // 2, y + 5), 0, 0.51, (255, 255, 255), 1, aa)
    return encode(rgb)


def prepare(im, parts, a, b):
    from serein.matching.missing import hood_report_items

    groups = group(list(hood_report_items(a, parts)), list(hood_report_items(b, parts)))
    scale = min(1280 / max(im.size), 1.5)
    shape = tuple(max(1, round(s * scale)) for s in im.size)
    base = np.array(im.resize(shape))
    masks = {}
    active = {p for row, _ in groups for p in row["parts"]}
    for _, label, _, pm in parts:
        if label not in active:
            continue
        m = cv2.resize(pm.astype(np.uint8), shape, interpolation=cv2.INTER_NEAREST)
        if label in masks:
            masks[label] |= m
        else:
            masks[label] = m
    from serein.rendering.panel_report import packed_parts

    return base, groups, list(masks.items()), scale, packed_parts(parts, active, (im.height, im.width))


def apply_review(rows, answer):
    if answer.get("status") != "reviewed":
        return answer.get("status", "unavailable")
    choices = answer["items"]
    if len(choices) != len(rows) or {v["id"] for v in choices} != {r["id"] for r in rows}:
        return "incomplete"
    edits = []
    for row in rows:
        action = next(v for v in choices if v["id"] == row["id"])
        if action["decision"] not in ["keep", "dismiss"]:
            return "incomplete"
        edit = {}
        if action["part"] in row["parts"]:
            edit["part"] = action["part"]
        if action["damage"] in row["damage"]:
            edit["label"] = action["damage"]
        if (
            row["level"] == "Medium"
            and action["decision"] == "dismiss"
            and str(action.get("reason", "")).strip()
        ):
            edit.update(decision="dismiss", reason=str(action["reason"])[:150])
        edits.append(edit)
    for row, edit in zip(rows, edits):
        row.update(edit)
    return "reviewed"


from serein.review.luna import review as request_luna
from serein.native import overlap as count_overlap


def complete(result, luna, compact=False):
    now = time.monotonic()
    evidence = result.pop("_evidence", None)
    if evidence is None:
        return result
    base, groups, masks, scale, native = evidence
    rows = [row for row, _ in groups]
    overlay = draw(*evidence[:4]) if luna or not compact else None
    status = "local"
    if luna:
        status = "empty" if not rows else "size_limit"
        if 0 < len(rows) <= 32:
            try:
                regions = [{k: r[k] for k in ("id", "level", "parts", "damage")} for r in rows]
                answer = request_luna(dict(regions=regions, photo=encode(base), labels=overlay))
                status = apply_review(rows, answer)
            except Exception:
                status = "unavailable"
    kept = [g for g in groups if g[0]["decision"] == "keep"]
    dropped = [r for r in rows if r["decision"] == "dismiss"]
    if dropped and not compact:
        overlay = draw(base, kept, masks, scale)
    from serein.rendering.panel_report import summarize

    panels, result["condition_photos"] = summarize(base, kept, native, scale, encode)
    if compact:
        from serein.rendering.scene import damage_scene

        result["_scene"] = damage_scene(base, kept, scale)
    result["inspection_jpeg"] = overlay
    result["report"]["inspection"] = dict(
        review=status,
        model="gpt-6-luna" if status == "reviewed" else None,
        threshold=THRESHOLD,
        panels=panels,
        version=2,
        extent_basis="Union of retained masks clipped to the visible part, in upright image pixels",
        position_basis="Center of the affected area relative to the visible panel as photographed",
        findings=[r for r, _ in kept],
        dismissed=dropped,
    )
    timings = result["timings_ms"]
    timings["report"] = round((time.monotonic() - now) * 1000, 2)
    timings["total"] = round(timings["total"] + timings["report"], 2)
    result["elapsed_s"] = round(timings["total"] / 1000, 3)
    return result
