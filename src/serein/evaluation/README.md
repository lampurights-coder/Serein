# Offline evaluation

Run at the Serein root with the existing `sam` interpreter.

    PYTHONPATH=src python -B -m serein.evaluation.run frozen-manifest.json
    PYTHONPATH=src python -B -m serein.evaluation.reconcile /path/to/ledger.sqlite3 trusted-receipts.jsonl

Evaluation takes cases, recorded results, optional quota targets and review
measurements. Each case needs an opaque ID, vehicle/case group, source
provenance and human-adjudicated reference findings. A finding specifies its
part, type, optional known side and upright pixel box. Record A, B and C for
each held-out case. An empty result is an empty list. Keep known training
overlap in the tuning set. A confidence-only change has a calibration effect
but leaves detection F1 unchanged. Owner approval is required to define any
confidence-specific authority gate. Real measurements still require an
independent held-out set, agreed sample minimums and separate authorization.

Receipt import previews by default. Use `--apply` with trusted call-specific
provider evidence. Each JSON Lines record needs `evidence_id`, `owner`,
`provider_id`, `amount` as an exact decimal string, `currency`, `source` and
`confirmed_at`. Unmatched, ambiguous and conflicting receipts do not alter a
confirmed payment. Aggregate statements supply no call-level evidence.
