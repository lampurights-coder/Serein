# Inspection archive quickstart

The dated prefix has this layout.

```text
2026/12/26/<inspection-id>/
  image.png
  parts/
    P11.json
  damage/
    F21.json
```

A part file contains its label and numeric segment.

```json
{
  "label": "front bumper",
  "segment": [
    [500, 380, 460]
  ]
}
```

A damage file contains the damage label, the relative path to its part JSON, and the numeric segment. The part field is null when Serein cannot assign the finding.

```json
{
  "label": "dent",
  "part": "parts/P11.json",
  "segment": [
    [524, 401, 422]
  ]
}
```

Each span is [y, x_start, x_end] in pixels on image.png with an exclusive x_end. Row 500 in the part example covers x positions 380 through 459. Multiple spans can represent holes or separate regions.

Open the archive status with GET /v3/inspections/{inspection_id}/archive. The metadata endpoint returns the image path and lists of relative part and damage paths. The metadata response is generated for the API and has no separate stored JSON file.

Serein keeps the original upload bytes, reports and evidence in SQLite. The comparison UI uses its existing routes. Archived overlay requests use the upright reference image and the existing tile API can recreate its previews from the numeric masks. If MinIO cannot serve the archive, these routes use SQLite.
