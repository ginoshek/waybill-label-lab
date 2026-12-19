"""Run a real two-policy comparison with an offline llama.cpp server."""

import argparse
import contextlib
import hashlib
import json
import os
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import before
import probe
import route
import spans

DATA = Path(__file__).resolve().parents[1] / "data"
WEIGHT = "qwen2.5-0.5b-instruct-q4_k_m.gguf"


def read(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def healthy():
    try:
        conn = probe.Private("localhost", timeout=2)
        conn.request("GET", "/health")
        response = conn.getresponse()
        response.read()
        conn.close()
        return response.status == 200
    except OSError:
        return False


@contextlib.contextmanager
def engine(server, weights):
    if not server.is_file():
        raise ValueError("A local llama-server executable is required")
    with weights.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != read("inputs.json")[WEIGHT]:
        raise ValueError("Expected the pinned Q4_K_M GGUF")
    with tempfile.TemporaryDirectory(prefix="waybill-", dir="/tmp") as d:
        probe.SOCKET = str(Path(d) / "run.sock")
        args = [
            str(server.resolve()),
            "--host",
            probe.SOCKET,
            "--offline",
            "--no-agent",
            "--no-ui",
            "--no-ui-mcp-proxy",
            "-m",
            str(weights.resolve()),
            "--ctx-size",
            "3072",
            "--parallel",
            "1",
            "--threads",
            "3",
            "--n-gpu-layers",
            "0",
            "--alias",
            spans.MODEL,
            "--no-cache-prompt",
        ]
        env = {"HOME": d, "TMPDIR": d, "PATH": os.defpath, "LANG": "en_US.UTF-8"}
        proc = subprocess.Popen(
            args, cwd=d, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env
        )
        try:
            for _ in range(640):
                if healthy():
                    break
                if proc.poll() is not None:
                    raise RuntimeError("Check the server build and model file")
                time.sleep(0.125)
            else:
                raise TimeoutError("Server startup")
            yield
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            probe.SOCKET = None


def timeline(transport, trace):
    # Read just the spans we captured in this process. Never log a DSN.
    rows = []
    with transport.lock:
        for message in transport.captured:
            for payload in message.splitlines():
                obj = json.loads(payload)
                if not isinstance(obj, dict) or obj.get("version") != 2:
                    continue
                for span in obj.get("items", []):
                    if span.get("trace_id") == trace:
                        rows.append(span)
    (root,) = [s for s in rows if s.get("is_segment")]
    zero = root["start_timestamp"]
    out = []
    for s in sorted(rows, key=lambda x: x["start_timestamp"]):
        attrs = {
            k: v["value"]
            for k, v in s["attributes"].items()
            if k.startswith(("sign.", "gen_ai.usage."))
        }
        out.append(
            {
                "name": s["name"],
                "start_ms": round(1000 * (s["start_timestamp"] - zero), 3),
                "end_ms": round(1000 * (s["end_timestamp"] - zero), 3),
                "values": attrs,
            }
        )
    return out


def run_one(policy, case, pair, transport):
    spans.sdk.new_trace()
    probe.pixels.cache_clear()
    print(
        "Running", case, policy.AGENT if policy is route else "WaybillRetry", flush=True
    )
    r = policy.run(pair, case)
    spans.sdk.flush(timeout=10)
    if isinstance(transport, spans.Local):
        r["timeline"] = timeline(transport, r["trace"])
        for s in r["timeline"]:
            print(f"{s['start_ms']:9.3f} ms  {s['name']:<34} {json.dumps(s['values'])}")
    print(
        "Output", json.dumps(r["answer"], ensure_ascii=False), r["measured"], flush=True
    )
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", default="p02", help="ID from data/cases.json or all")
    p.add_argument("--server", type=Path, required=True, help="llama-server executable")
    p.add_argument("--model", type=Path, required=True, help="GGUF weights")
    p.add_argument("--record", type=Path, help="write a new JSON recording")
    p.add_argument(
        "--send", action="store_true", help="send synthetic spans to your WAYBILL_DSN"
    )
    args = p.parse_args()
    rows = [c for c in read("cases.json") if args.case in (c["id"], "all")]
    if not rows:
        p.error("unknown case")
    if args.record and args.record.exists():
        p.error("recording destination exists")
    dsn = os.getenv("WAYBILL_DSN", "") if args.send else ""
    if args.send and not dsn.startswith("https://"):
        p.error("set WAYBILL_DSN to your own HTTPS DSN")
    result = {"started": datetime.now(UTC).isoformat(), "runs": []}
    with engine(args.server, args.model):
        transport = spans.begin(dsn)
        for i, item in enumerate(rows):
            pair = {k: item[k] for k in "ab"}
            print("Input", json.dumps(pair, ensure_ascii=False), flush=True)
            policies = (before, route) if i % 2 == 0 else (route, before)
            for policy in policies:
                result["runs"].append(run_one(policy, item["id"], pair, transport))
    if args.record:
        with args.record.open("x", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
