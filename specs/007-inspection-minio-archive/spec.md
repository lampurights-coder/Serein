# Serein inspection archive

## User scenarios and testing

- Upload an inspection and see the same comparison report. Its dated MinIO path contains one reference image and two folders.
- Open a part JSON to read its label and numeric segment. Open a damage JSON to read its label, numeric segment and the path to the part it belongs to.
- Reopen the supplied archived inspection after migration and compare the displayed photo, overlays and tiles with the prior results.

## Requirements

- FR-001 Use YYYY/MM/DD/inspection-id based on the UTC inspection date.
- FR-002 Store only image.png, parts/Pn.json and damage/Fn.json in each completed archive.
- FR-003 Each part JSON contains label and segment. Each damage JSON contains label, segment and part. The part field is a relative JSON path or null when unassigned.
- FR-004 Use lossless numeric pixel spans on the upright reference photo. Do not duplicate the image for individual masks.
- FR-005 Keep the comparison UI, inference, matching, assignment and grouping unchanged. Retain original uploads and all reports in SQLite.
- FR-006 Preserve old archives in a private backup before removing the redundant objects. Persist retry work in SQLite.

## Success criteria

- The supplied inspection and a new upload contain just one image and both JSON folders.
- Every assigned finding links to an existing part JSON. Every archived mask decodes to the same pixels as the saved detection.
- The existing image and tile responses match their content before migration.
