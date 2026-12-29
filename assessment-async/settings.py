"""Validate private mounted settings before starting the Rust service."""
import os
from decimal import Decimal, InvalidOperation
from dotenv import dotenv_values


def settings(path):
    raw = dotenv_values(path, interpolate=False)
    try:
        area = Decimal(raw.get("FULL_AREA_PERCENT", "20"))
        threshold = int(raw.get("REPLACE_THRESHOLD", "45"))
        if not (0 < area <= 100 and area == area.quantize(Decimal(".01")) and 0 <= threshold <= 100):
            raise ValueError
    except (TypeError, InvalidOperation, ValueError):
        raise SystemExit("Invalid FULL_AREA_PERCENT or REPLACE_THRESHOLD") from None
    return dict(OPENAI_API_KEY=(raw.get("OPENAI_API_KEY") or "").strip(),
                FULL_AREA_PERCENT=str(area), REPLACE_THRESHOLD=str(threshold))


if __name__ == "__main__":
    os.environ.update(settings("/run/assessment.env"))
    os.execv("/app/assessment", ["assessment"])
