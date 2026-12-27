# Serein damage assessment

Standalone command on the 3090. Input is the minio_path returned by merge-car-damage-part. No running API, GPU or new weights needed.

```sh
cd /home/talie/arshia/Serein/assment-damage-persentage
photo=2026/12/27/5cef0304171f45bab18623a1c76c862b
/conda/custom/env/sam/bin/python -B assess.py "$photo"
/conda/custom/env/sam/bin/python -B assess.py "$photo" --run
```

The first command only reads MinIO, creating state/<inspection_id>/preview.jpg and evidence.json. The second sends the resized photo, overlay and evidence to OpenAI for one paid assessment if needed. Existing result.json is reused. Keep state on the same host. The exclusive request.id file prevents duplicate dispatch even on timeout or invalid output. If a request fails, inspect receipt.json when available and check provider status. There is no automatic retry or second review. Separate copies without shared state cannot coordinate.

Uses the existing sam environment with numpy, pillow, minio, python-dotenv, httpx and pytest. Reads ~/.config/serein/minio.env and ~/.config/serein/openai.key or OPENAI_API_KEY. The client only lists and downloads objects. It uses the existing MinIO credentials, which may have wider rights. Keep state private. No database writes to Serein.

## Rules
- First ask Luna to identify each cyan missing area by F ID using supported component names. Unknown identities require human review. Missing areas are separate recommendations and do not change links in MinIO.
- Any linked damage to a windshield or lamp, including a scratch, gets replace without a score. The same applies to a missing lamp identified by Luna.
- Other affected parts get integer points from Luna. Area 0 to 60, dislocation 0 to 10, count 0 to 30. At least 1/8 of the visible part earns all 60 area points, measured before rounding. The viewer and CLI recalculate cached scores without another call and leave historical files untouched. The area percentage is the union of damage masks clipped to the visible part. Repeated pixels count once. Prompt guidance suggests 10 points per distinct damage up to 30. Only a listed dislocation can receive dislocation points.
- Total above 60 gives replace. Otherwise repair. Non-missing damage without a part reference is listed separately as unresolved. Distinct part IDs are preserved.
- Decisions are preliminary visual suggestions under this project policy. They do not certify roadworthiness or actual repairability.
- result.json includes token usage if supplied. Usage is not an invoice.

## Verification
Run /conda/custom/env/sam/bin/python -B -m pytest -q -p no:cacheprovider test_assess.py from this folder. The tests use no paid calls.
