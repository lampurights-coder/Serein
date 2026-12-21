"""Offline JSON Lines importer for trustworthy call-specific provider receipts."""

import argparse
from pathlib import Path
import json
from collections import Counter

from serein.review.billing import apply_receipt
from serein.storage.repository import Repository


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("receipts", type=Path)
    parser.add_argument(
        "--apply", action="store_true", help="write verified receipts to the named database"
    )
    args = parser.parse_args()
    if not args.database.is_file():
        parser.error("Choose an existing Serein or test ledger")
    repo = Repository(args.database.resolve())
    report = Counter()
    with args.receipts.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                report[apply_receipt(repo, json.loads(line), dry_run=not args.apply)] += 1
    print(json.dumps(dict(applied=args.apply, counts=report), sort_keys=True))


if __name__ == "__main__":
    main()
