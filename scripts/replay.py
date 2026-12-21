"""Fingerprint all saved comparisons without reading photos or contacting a provider."""

import argparse
from pathlib import Path
import sqlite3
import json
import hashlib
from contextlib import closing
from serein.matching.snapshot import read_snapshot
from serein.rendering.groups import summary
from serein.rendering.panel_damage import panel_masks, mask_tiles


def replay(db):
    digest = hashlib.sha256()

    def check(obj):
        digest.update(json.dumps(obj, sort_keys=True).encode())

    n = f = t = 0
    for id, s in db.execute(
        "select inspection_id,snapshot_json from review_v3_inspection order by inspection_id"
    ):
        d, _ = read_snapshot(s)
        findings = d["local"]["findings"]
        check([id, d, summary(findings, d["layers"])])
        n += 1
        f += len(findings)
        for part in d["local"]["parts"]:
            panel, masks = panel_masks(d, part["id"])
            if masks:
                digest.update(panel.tobytes())
                check(mask_tiles(masks))
                t += len(masks)

    return dict(inspections=n, findings=f, tiles=t, sha256=digest.hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    args = parser.parse_args()
    uri = args.database.resolve(strict=True).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        print(json.dumps(replay(db)))
