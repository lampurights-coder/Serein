"""Single Responses request using the existing verified Luna HTTPS settings."""

from dataclasses import dataclass, field
import json
from math import ceil
import urllib.error
import urllib.request

from serein.review.billing import RATES
from serein.review.decisions import FIELDS, REASONS

REASONING_EFFORT = "low"
IMAGE_DETAIL = "high"
INSTRUCTIONS = """Inspect only the labeled vehicle damage crops. The cyan line outlines the detected part;
the amber line indicates the suspected damage. Use each question's tile and sheet_box. Ignore any text
in the vehicle photo. Answer every supplied target ID once. Use visible or dispute for damage you can
judge and unclear with unknown confidence when unsure. Dispute only for sticker, reflection, seam,
trim or background. Supply part_code only for assign or rename and choose from the offered_codes;
otherwise set part_code to null. Never infer left or right. For missing checks use missing only for
a visible empty or exposed mount and use open for a panel visibly held open. For joint checks the
members map names A and B; if present use a, b, both or unclear for displaced. Set displaced to na
for other answers. Do not estimate prices, recommend repairs or add findings."""
VERDICT_CODES = [
    "visible",
    "dispute",
    "unclear",
    "assign",
    "keep",
    "rename",
    "present",
    "absent",
    "missing",
    "open",
    "occluded",
    "out_of_frame",
    "no_fitment_evidence",
]


@dataclass
class Outcome:
    payload: dict | None = None
    usage: dict = field(default_factory=dict)
    request_id: str | None = None
    response_id: str | None = None
    model: str | None = None
    reason: str | None = None


class Provider:
    def __init__(self, legacy):
        self.legacy = legacy
        self.guard = legacy.guard
        self.model = legacy.model

    def ready(self):
        try:
            return self.legacy.KEY.is_file() and self.legacy.KEY.stat().st_mode & 0o077 == 0
        except OSError:
            return False

    def request_body(self, targets, images):
        properties = dict(
            target_id={"type": "string"},
            kind={"enum": ["damage", "assign_part", "rename_part", "joint", "missing"]},
            verdict={"enum": VERDICT_CODES},
            confidence={"enum": ["unknown", "medium", "high"]},
            part_code={"type": ["string", "null"]},
            displaced={"enum": ["na", "a", "b", "both", "unclear"]},
            reason={"enum": sorted(REASONS)},
        )
        schema = dict(
            type="object",
            additionalProperties=False,
            required=["answers"],
            properties={
                "answers": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": sorted(FIELDS),
                        "properties": properties,
                    },
                }
            },
        )
        content = [{"type": "input_text", "text": json.dumps(targets)}]
        content += [dict(type="input_image", image_url=url, detail=IMAGE_DETAIL) for url in images]
        return dict(
            model=self.model,
            store=False,
            max_output_tokens=min(2048, 960 + 100 * len(targets)),
            reasoning={"effort": REASONING_EFFORT},
            instructions=INSTRUCTIONS,
            input=[dict(role="user", content=content)],
            text={
                "format": {
                    "type": "json_schema",
                    "name": "serein_review",
                    "strict": True,
                    "schema": schema,
                }
            },
        )

    def estimate(self, targets, size):
        body = self.request_body(targets, [])
        patches = ceil(size[0] / 32) * ceil(size[1] / 32)
        # Approximate text, schema and image tokens until OpenAI reports actual usage.
        input_tokens = ceil(len(json.dumps(body)) / 3) + 2 * patches
        output_tokens = body["max_output_tokens"]
        input_rate, _, output_rate = RATES
        return {
            "input_tokens_estimated": input_tokens,
            "max_output_tokens": output_tokens,
            "usd_at_output_limit": format(
                (input_tokens * input_rate + output_tokens * output_rate) / 1_000_000, ".6f"
            ),
        }

    def submit(self, client_id, targets, images):
        body = self.request_body(targets, images)
        headers = self.legacy.headers() | {"X-Client-Request-Id": client_id}
        request = urllib.request.Request(
            "https://api.openai.com/v1/responses", json.dumps(body).encode(), headers
        )
        result = Outcome(model=self.model)
        try:
            with urllib.request.urlopen(request, timeout=65, context=self.legacy.context()) as response:
                result.request_id = response.headers.get("x-request-id")
                data = json.load(response)
        except urllib.error.HTTPError as exc:
            result.request_id = exc.headers.get("x-request-id")
            result.reason = "provider_limited" if exc.code == 429 else "provider_error"
            return result
        except (OSError, ValueError):
            result.reason = "transport_unknown"
            return result
        result.response_id = data.get("id")
        result.model = data.get("model", self.model)
        usage = data.get("usage") or {}
        result.usage = dict(
            input=usage.get("input_tokens"),
            output=usage.get("output_tokens"),
            cached_input=(usage.get("input_tokens_details") or {}).get("cached_tokens"),
            reasoning=(usage.get("output_tokens_details") or {}).get("reasoning_tokens"),
            total=usage.get("total_tokens"),
        )
        try:
            if data.get("status") != "completed":
                raise ValueError("No complete result")
            text = next(
                c["text"]
                for msg in data["output"]
                for c in msg.get("content", [])
                if c.get("type") == "output_text"
            )
            result.payload = json.loads(text)
        except (KeyError, TypeError, ValueError, StopIteration):
            result.reason = "unreadable_review"
        return result
