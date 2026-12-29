# Serein damage assessment

Standalone command on the 3090. Input is the minio_path returned by merge-car-damage-part. No running API, GPU or new weights needed.

```sh
cd /home/talie/arshia/Serein/assment-damage-persentage
photo=2026/12/27/5cef0304171f45bab18623a1c76c862b
/conda/custom/env/sam/bin/python -B assess.py "$photo"
/conda/custom/env/sam/bin/python -B assess.py "$photo" --run
```

The first command only reads MinIO, creating state/<inspection_id>/preview.jpg and evidence.json. The second sends the resized photo, overlay and evidence to the configured provider for one paid assessment if needed. Existing result.json is reused. Keep state on the same host. The exclusive request.id file prevents duplicate dispatch even on timeout or invalid output. If a request fails, the viewer offers Retry assessment with a new paid-call confirmation. The original request ID and any receipt are kept under attempts/. A lock prevents simultaneous requests for one inspection. The viewer also offers Run again for completed inspections. A confirmed rerun can use different settings and keeps the previous valid report if the new request fails. Separate copies without shared state cannot coordinate.

Uses the existing sam environment with numpy, scipy, pillow, minio, python-dotenv, httpx, filelock and pytest. Reads ~/.config/serein/minio.env and ~/.config/serein/openai.key or OPENAI_API_KEY. Set SEREIN_ASSESSMENT_PROVIDER=avalai to use Gemini 2.5 Flash-Lite on AvalAI Chat Completions. Configure AVALAI_API_KEY or ~/.config/serein/avalai.key. The default is direct OpenAI. Both OpenAI and GapGPT use medium reasoning effort for Luna. The client only lists and downloads objects. It uses the existing MinIO credentials, which may have wider rights. Keep state private. No database writes to Serein.

## Rules
- First ask Luna to identify each cyan missing area by F ID using supported component names. For an otherwise unknown standalone vacancy, the same response may instead link a visible displaced part by its exact nearby P ID. The candidate window uses the Serein seam distance (24 pixels at 1024 by 768), excluding wheels and windshields. The viewer shows the archived mask under dislocation on that part and keeps one score per panel. Gap pixels do not inflate the panel coverage. Unsupported or ambiguous identities require human review. Missing areas are separate recommendations and do not change links in MinIO.
- Any linked damage to a windshield or lamp, including a scratch, gets replace without a score. The same applies to a missing lamp identified by Luna.
- Other affected parts get integer points from Luna. Area 0 to 60, dislocation 0 to 10, count 0 to 30. The assessor combines multiple IDs for the same front or rear bumper into one score. It shows any matched missing-section mask in the same row and excludes that vacancy from visible damage coverage. Older duplicate scores are flagged for reassessment. The full area threshold defaults to 20 percent of estimated whole-part area on visually reviewed panels, measured before rounding. Change Full area score at (%) in the viewer or edit assessment_config.json to change the default. Saved scores reflect the rules at the time of the call. The area percentage is the union of damage masks clipped to the visible part. Repeated pixels count once. Prompt guidance suggests 10 points per distinct damage up to 30. Only a listed dislocation can receive dislocation points.
- Total above 45 gives replace. Otherwise repair. Non-missing damage without a part reference is listed separately as unresolved. Distinct part IDs are preserved.
- Decisions are preliminary visual suggestions under this project policy. They do not certify roadworthiness or actual repairability.
- result.json includes token usage if supplied. Usage is not an invoice.

## Verification
Run /conda/custom/env/sam/bin/python -B -m pytest -q -p no:cacheprovider test_assess.py from this folder. The tests use no paid calls.

## Photo-based assessment

The original and the marked copy are sent together. Green IDs and outlines identify the actual affected masks. The viewer and CLI read the matching inspection's view and damage confidence from the local catalog when available. These are hints and original damage ratings. The photo review returns a viewpoint, camera elevation, name and vehicle-relative side with a short visible cue. It can correct a name within its material group, including the side of a lamp. A correction stays on the same P ID in the saved assessment. The detected label and mask remain available. Only the existing moves, merges and missing-component workflows can edit the archive.

The VLM estimates a quarter, half, full or unknown visibility for each affected part. Damage on 40% of a visible quarter accounts for about 10% of the whole part. Below the threshold or with unknown visibility the VLM judges area without a mandatory 60. No second multiplier applies to points, count or displacement. These percentages estimate visible evidence and do not measure hidden damage. The local fallback retains the mask-only calculation. Historical assessments retain their original scores until an explicit rerun.

Automatic replacements remain unscored. Explicitly requesting visual assessment on an automatic-only photo checks the names and side in one paid request. Viewing a preview does not contact a provider.
