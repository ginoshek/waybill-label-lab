"""A post-hoc probe, separate from the 20 scored pairs. Requires local model files."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import before
import probe
import spans
from run import engine, read, timeline

# These test values are deliberately synthetic. Only the first row is true.
TESTS = [
    ("measured", 186.0, 186.0),
    ("equal-197", 197.0, 197.0),
    ("equal-211", 211.0, 211.0),
    ("mixed", 197.0, 211.0),
    ("reversed", 211.0, 197.0),
    ("no-widths", None, None),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--server", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--record", type=Path, required=True)
    args = ap.parse_args()
    if args.record.exists():
        ap.error("recording destination exists")
    (case,) = [r for r in read("cases.json") if r["id"] == "p02"]
    source = {k: case[k] for k in "ab"}
    (original,) = [
        r for r in read("pairs20.json") if r["case"] == "p02" and r["policy"] == "retry"
    ]
    first = original["calls"][0]
    measured = probe.measure(first["answer"])
    if measured["width_px"] != {"a": 186.0, "b": 186.0}:
        raise ValueError(
            "Use the reference fonts so the control matches the experiment"
        )
    suffix = ". Shorten to at most 180 px EACH. Keep the different branch in each. Keep the shared place. Return the pair."
    record = {
        "started": datetime.now(UTC).isoformat(),
        "case": case,
        "first": first["raw"],
        "trials": [],
    }
    with engine(args.server, args.model):
        transport = spans.begin()
        for name, a, b in TESTS:
            values = measured.copy()
            if a is None:
                values.pop("width_px")
            else:
                values["width_px"] = {"a": a, "b": b}
            msg = "Measured " + json.dumps(values) + suffix
            history = [
                {"role": "assistant", "content": first["raw"]},
                {"role": "user", "content": msg},
            ]
            spans.sdk.new_trace()
            with spans.span(
                "invoke_agent",
                "WidthProbe",
                "WidthProbe",
                {"sign.case": "p02", "sign.policy": name},
            ) as root:
                answer = before.model(source, history, "WidthProbe", 2)
                m = before.measure(answer["answer"], "WidthProbe")
            spans.sdk.flush(timeout=8)
            out = {
                "test": name,
                "feedback": msg,
                "result": answer,
                "measured": m,
                "trace": root.trace_id,
                "timeline": timeline(transport, root.trace_id),
            }
            record["trials"].append(out)
            print(name, answer["answer"], m["ok"], flush=True)
    with args.record.open("x", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
