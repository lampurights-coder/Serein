"""Local diagnostics. Only the summary goes to the viewer."""
from collections import Counter
from datetime import datetime, timezone
import json
import logging
import os
import re
from time import monotonic

import httpx

log = logging.getLogger("uvicorn.error")


def target_id(value):
    return value if isinstance(value, str) and re.fullmatch(r"[PF][0-9]{1,8}", value) else "invalid ID"


def explain(exc, stage, data, rows, limits):
    if isinstance(exc, httpx.HTTPStatusError):
        return f"Provider returned HTTP {exc.response.status_code}."
    if isinstance(exc, httpx.TimeoutException):
        return "The provider timed out."
    if isinstance(exc, json.JSONDecodeError):
        return f"Invalid JSON at line {exc.lineno}, column {exc.colno}."
    if isinstance(exc, KeyError) and str(exc.args[0]) in {"rows","id","label","points","reason","output","content","text","keep","drop","part_id","finding_id"}:
        return f"Missing field {exc.args[0]}."
    if stage == "Validate scores" and isinstance(rows, list):
        expected = {t["id"]: t for t in data["targets"]}
        seen = Counter(target_id(r.get("id")) if isinstance(r,dict) else "invalid row" for r in rows)
        errors = []
        for title, ids in (("Missing", expected.keys()-seen.keys()), ("Unexpected", seen.keys()-expected.keys()),
                           ("Repeated", [k for k,v in seen.items() if v > 1])):
            if ids:
                errors.append(title + " " + ", ".join(sorted(ids)))
        if errors:
            return ". ".join(errors) + "."
        for row in rows:
            pid = row["id"]
            target = expected[pid]
            if target["label"] != "missing part" and row.get("label") != target["label"]:
                return f'{pid} requires the exact part name ?{target["label"]}?.'
            if str(exc).startswith("Invalid score for " + pid) and isinstance(row.get("points"), dict):
                for key, limit in limits.items():
                    value = row["points"].get(key)
                    if type(value) is not int or not 0 <= value <= limit:
                        return f"{pid} needs an integer {key} score between 0 and {limit}."
    # Never expose exception text from the transport, filesystem or MinIO.
    if type(exc) is ValueError and stage in {"Validate scores","Check response","Apply part corrections"}:
        if str(exc).startswith(("Incomplete ", "Invalid ", "Unexpected or unsupported part correction",
                                "Archive changed since the preview", "Duplicate or unexpected target",
                                "Part ID is only valid", "Only a missing-part", "No dislocation evidence",
                                "Expected no score")):
            return str(exc)[:180]
    return f"{type(exc).__name__} during {stage.lower()}."


def record_failure(folder, stage, exc, route, body, receipt, data, rows, text, start, limits):
    try:
        detail = dict(stage=stage, reason=explain(exc, stage, data, rows, limits),
                      provider=route, model=body["model"], effort=body["reasoning"]["effort"],
                      seconds=round(monotonic()-start, 2), time=datetime.now(timezone.utc).isoformat(),
                      tokens=(receipt.get("usage") or {}).get("output_tokens"),
                      limit=body["max_output_tokens"], expected=[t["id"] for t in data["targets"]],
                      received=[target_id(r.get("id")) if isinstance(r,dict) else "invalid row"
                                for r in rows] if isinstance(rows,list) else [])
        tmp = folder / "failure.tmp"
        with open(tmp, "w", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
            json.dump(dict(summary=detail, reply=text), stream)
        tmp.replace(folder / "failure.json")
        log.warning("Assessment %s %s %s %s", folder.name, route, stage, detail["reason"])
    except Exception:
        log.warning("Could not save assessment diagnostics for %s", folder.name)


def history(folder):
    records = []
    for root in [folder, *(folder / "attempts").glob("*")]:
        try:
            failure = root / "failure.json"
            receipt = root / "receipt.json"
            if failure.exists():
                records.append(json.loads(failure.read_text())["summary"])
            elif receipt.exists() and not (root / "result.json").exists():
                r = json.loads(receipt.read_text())
                records.append(dict(provider=r.get("provider"), model=r.get("model"),
                    effort=r.get("reasoning_effort"), tokens=(r.get("usage") or {}).get("output_tokens"),
                    limit=r.get("max_output_tokens"), stage="Receipt only",
                    time=datetime.fromtimestamp(receipt.stat().st_mtime, timezone.utc).isoformat(),
                    reason="No failure details recorded for this attempt."))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sorted(records, key=lambda r:r["time"], reverse=True)[:10]

