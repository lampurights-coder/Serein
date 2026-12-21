import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from jsonschema import Draft202012Validator

CONTRACTS = Path(__file__).parent / "contracts"


def validator_and_example(name="inspection"):
    schema,example = [json.loads((CONTRACTS/f"{name}.{k}.json").read_text()) for k in ("schema","example")]
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema),example


def test_source_hashes_and_examples():
    manifest = json.loads((CONTRACTS/"manifest.json").read_text())
    for path,expected in manifest.items():
        assert sha256((CONTRACTS/path).read_bytes()).hexdigest() == expected, path
    for name in ("inspection","luna-response"):
        schema,example = validator_and_example(name)
        schema.validate(example)


def test_schema_rejects_positive_confirmed_zero_and_missing_billing():
    schema,example = validator_and_example()
    altered = deepcopy(example)
    altered["attempts"][0]["billing"].update(status="confirmed_no_charge",confirmed=dict(amount="1.23",currency="USD"))
    assert not schema.is_valid(altered)
    altered = deepcopy(example)
    altered["attempts"][0]["billing"] = None
    assert not schema.is_valid(altered)
