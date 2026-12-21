"""Keep original missing-part suggestions and conservative interpretation hints."""


def assessments(findings, layers):
    result = []
    for finding in findings:
        if finding["damage_type"] != "missing part":
            continue
        packed = layers[finding["id"]]["damage"]
        x, y, w, h = packed["box"]
        fw, fh = packed["frame"]
        clipped = x == 0 or y == 0 or x + w == fw or y + h == fh
        result.append(
            dict(
                finding_id=finding["id"],
                evidence_ids=finding["evidence_ids"],
                expected_part=finding["assignment"]["name"],
                pre_check_hints=["touches_frame"] if clipped else [],
                final_state="indeterminate",
                reason="Removal requires positive visual evidence",
            )
        )
    return result
