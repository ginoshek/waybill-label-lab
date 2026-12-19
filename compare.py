"""Compare every result from a second offline run against the first."""

import argparse
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


def stable(row):
    # Include all model answers, token counts, measurements and candidate lists.
    fields = {k: v for k, v in row.items() if k not in ("elapsed", "trace", "timeline")}
    fields["calls"] = [
        {key: value for key, value in x.items() if key != "sec"} for x in row["calls"]
    ]
    return fields


def indexed(rows):
    table = {(row["case"], row["policy"]): row for row in rows}
    if len(table) != 40 or len(rows) != 40:
        raise ValueError("Expected the two policies on all 20 cases")
    return table


def compare(path):
    original = indexed(json.loads((DATA / "pairs20.json").read_bytes()))
    check = indexed(json.loads(path.read_bytes())["runs"])
    if set(original) != set(check):
        raise ValueError("Cases or policy names differ")
    errors = []
    for key, row in original.items():
        a, b = stable(row), stable(check[key])
        if a != b:
            fields = ", ".join(
                k
                for k in sorted(set(a) | set(b))
                if k not in a or k not in b or a[k] != b[k]
            )
            errors.append(f"{key[0]} {key[1]} differs in {fields}")
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "recording", nargs="?", type=Path, default=DATA / "replication.json"
    )
    try:
        problems = compare(parser.parse_args().recording)
    except (ValueError, OSError, TypeError, KeyError) as exc:
        parser.exit(2, f"Cannot compare recordings. {exc}\n")
    if problems:
        parser.exit(1, "\n".join(problems) + "\n")
    print("40/40 records agree on answers, measurements, choices and token counts.")
