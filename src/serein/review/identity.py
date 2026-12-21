from serein.models import canonical, digest

PROMPT_VERSION = "serein-v3-crop-sheet-1"


def input_key(record, questions, model, preview):
    identity = dict(
        owner=record.owner,
        input_digest=record.input_digest,
        snapshot=record.snapshot_id,
        processing=record.settings_json,
        targets=questions,
        model=model,
        prompt_version=PROMPT_VERSION,
        image_detail="high",
        preview=preview,
    )
    serialized = canonical(identity)
    return digest(serialized.encode()), serialized
