"""Recompute the 20-pair comparison offline with Python 3.8+.

Run python3 -IB verify.py [data_dir]. The default is data/ beside this file.
Inputs are recorded outputs and pixel widths. No font renderer or model runs.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
from statistics import median

POLICIES = ("lead", "once", "retry", "rules", "route")
RUNS = ("retry", "route")
LIMIT = 180


def check(condition, message):
    if not condition:
        raise ValueError(message)


def unique(pairs):
    pairs = list(pairs)
    obj = dict(pairs)
    check(len(pairs) == len(obj), "Duplicate key or identifier")
    return obj


def read(folder, name):
    return json.loads((folder / (name + ".json")).read_text(encoding="utf-8"),
                      object_pairs_hook=unique)


def contains(text, phrases):
    """A match cannot start or end inside an ASCII letter/number sequence."""
    return any(re.search(r"(?<![a-z0-9])" + re.escape(s) + r"(?![a-z0-9])",
                         text, re.ASCII | re.IGNORECASE) for s in phrases)


def meaning(pair, key):
    return all(contains(pair[x], key["common"])
               and contains(pair[x], key[x + "_need"])
               and not contains(pair[x], key[y + "_need"])
               for x, y in (("a", "b"), ("b", "a")))


def score(pair, key, longest):
    check(set(pair) == {"a", "b"} and all(s.strip() for s in pair.values()), "Empty label")
    check(math.isfinite(longest) and longest > 0, "Invalid width")
    fit = longest <= LIMIT and pair["a"] != pair["b"]
    correct = meaning(pair, key)
    return dict(answer=pair, longest=longest, fit=fit, meaning=correct, both=fit and correct)


def p95(values):
    return sorted(values)[math.ceil(.95 * len(values)) - 1]


def tokens(call):
    t = call["tokens"]
    parts = [t[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")]
    check(all(type(n) is int and n >= 0 for n in parts) and sum(parts[:2]) == parts[2],
          "Inconsistent token counts")
    check(call["sec"] > 0 and call["finish"] == "stop"
          and json.loads(call["raw"], object_pairs_hook=unique) == call["answer"],
          "Inconsistent model response")
    return parts[2]


def verify(folder):
    cases = unique((r["id"], r) for r in read(folder, "cases"))
    keys = unique((r["id"], r) for r in read(folder, "labels"))
    jobs = unique(((r["case"], r["policy"]), r) for r in read(folder, "pairs20"))
    report = read(folder, "heldout-results")
    check(len(cases) == 20 and cases.keys() == keys.keys() == report["items"].keys(),
          "Expected 20 matching case IDs")
    check(set(report["totals"]) == set(POLICIES), "Missing or unexpected policy totals")
    check(set(jobs) == {(k, p) for k in cases for p in RUNS}, "Missing or unexpected run")
    check(len({r["trace"] for r in jobs.values()}) == len(jobs), "Duplicate trace")

    # For repeated strings, the final measurements must agree across runs.
    widths = {}
    for (k, p), r in jobs.items():
        m = r["measured"]
        for side in ("a", "b"):
            text, w = r["answer"][side], m["width_px"][side]
            check(0 < w < math.inf and widths.setdefault(text, w) == w, f"{k} {p} width")
        check(math.isfinite(r["elapsed"]) and r["elapsed"] > 0
              and sum(c["sec"] for c in r["calls"]) <= r["elapsed"] + .0001,
              f"{k} {p} elapsed time")

    rows = {p: {} for p in POLICIES}
    summary_only = Counter()
    for k, source in cases.items():
        original = {s: source[s] for s in ("a", "b")}
        check(meaning(original, keys[k]), f"{k} source conflicts with labels")
        retry, route = jobs[k, "retry"], jobs[k, "route"]
        calls, fallback, choices = retry["calls"], route["calls"], route["choices"]
        check(len(calls) <= 2 and len(fallback) <= 1 and bool(calls) == bool(choices),
              f"{k} call budget or bypass")
        check(bool(fallback) == ("once" in choices)
              and (not fallback or choices["once"] == fallback[0]["answer"]), f"{k} fallback")
        expected = report["items"][k]
        check(set(expected) == set(POLICIES), f"{k} policies")
        # In this run every selected candidate is deterministic. Check the
        # recorded rule output for exact text equality, without rerunning ranking.
        selected = choices[route["selected"]] if choices else original
        check(route["selected"] in ({"lead", "edges", "abbrev", "diff", "core"} if choices
                                    else {"original"}), f"{k} route selected a model answer")
        check(selected == expected["rules"]["answer"], f"{k} route and rules disagree")
        answers = dict(lead=choices.get("lead", original),
                       once=calls[0]["answer"] if calls else original,
                       retry=calls[-1]["answer"] if calls else original,
                       rules=expected["rules"]["answer"], route=selected)
        for p, pair in answers.items():
            if all(s in widths for s in pair.values()):
                longest = max(widths[s] for s in pair.values())
            else:
                # Some lead and first-call outputs have only a recorded maximum.
                check(p in ("lead", "once"), f"{k} {p} missing final measurement")
                longest = expected[p]["longest"]
                summary_only[p] += 1
            row = score(pair, keys[k], longest)
            if p in RUNS:
                r = jobs[k, p]
                m = r["measured"]
                check(r["answer"] == pair and m["ok"] == row["fit"]
                      and m["same"] == (pair["a"] == pair["b"]), f"{k} {p} final pair")
                row.update(trace=r["trace"], latency=r["elapsed"], selected=r.get("selected"),
                           tokens=[tokens(c) for c in r["calls"]])
            check(row == expected[p], f"{k} {p} differs from reported item")
            rows[p][k] = row
        check((len(calls) == 2) == (not rows["once"][k]["fit"]), f"{k} retry trigger")

    totals = {}
    for p, items in rows.items():
        t = {n: sum(r[n] for r in items.values()) for n in ("meaning", "fit", "both")}
        t["failed"] = [k for k, r in items.items() if not r["both"]]
        if p in RUNS:
            times = [r["latency"] for r in items.values()]
            usage = [r["tokens"] for r in items.values()]
            t.update(calls=sum(map(len, usage)), tokens=sum(map(sum, usage)),
                     extraCalls=sum(len(u) > 1 for u in usage), extraTokens=sum(sum(u[1:]) for u in usage),
                     total=math.fsum(times), median=median(times), p95=p95(times),
                     byMethod=dict(Counter(r["selected"] or p for r in items.values())))
        ref = report["totals"][p]
        check(t.keys() == ref.keys(), f"{p} missing or unexpected metric")
        for n, value in t.items():
            same = math.isclose(value, ref[n], rel_tol=1e-12) if n == "total" else value == ref[n]
            check(same, f"{p} {n} differs from reported total")
        totals[p] = t
    for a, b, field in (("once", "retry", "vsOnce"), ("retry", "route", "vsRetry"),
                        ("rules", "route", "vsRules")):
        delta = {label: [k for k in cases if rows[x][k]["both"] and not rows[y][k]["both"]]
                 for label, x, y in (("gained", b, a), ("lost", a, b))}
        check(delta == report[field], field + " changed")
    second = {k: jobs[k, "retry"]["calls"][1]["sec"] for k in cases
              if len(jobs[k, "retry"]["calls"]) == 2}
    return rows, totals, summary_only, second


def display(rows, totals, summary_only, second):
    print("20 pairs checked. Width requires both strings to be at most 180 px.")
    print("Fit also requires distinct strings. Pass requires fit and meaning.")
    print("Meaning requires the shared name and the correct branch on each side,")
    print("with no opposite branch. Matching uses whole words and listed aliases.")
    print("\nPolicy    Width  Fit  Meaning  Pass")
    for p, items in rows.items():
        t = totals[p]
        width = sum(r["longest"] <= LIMIT for r in items.values())
        print(f"{p:<9}{width:>6}{t['fit']:>5}{t['meaning']:>9}{t['both']:>6}")
    print("\nPolicy   Calls  Tokens  Tok med  Tok p95    Total s   Median s     P95 s")
    for p in RUNS:
        t = totals[p]
        usage = [sum(r["tokens"]) for r in rows[p].values()]
        print(f"{p:<8}{t['calls']:>6}{t['tokens']:>8}{median(usage):>9g}{p95(usage):>9}"
              f"{t['total']:>11.4f}{t['median']:>11.4f}{t['p95']:>10.4f}")
    print("Medians and nearest-rank P95 use all 20 pairs, including zero-call pairs.")
    print("\nSecond calls under retry. Each transition shows the first and final result.")
    print("For fit, meaning and pass, 1 means yes and 0 means no.")
    print("Case   Text changed   Max px    Fit   Meaning   Pass   Extra tokens   Extra s")
    for k, sec in second.items():
        first, last = rows["once"][k], rows["retry"][k]
        changed = "yes" if first["answer"] != last["answer"] else "no"
        fields = [f"{first[n]:g}->{last[n]:g}" for n in ("longest", "fit", "meaning", "both")]
        print(f"{k:<7}{changed:<13}{fields[0]:>8}{fields[1]:>7}{fields[2]:>10}"
              f"{fields[3]:>7}{last['tokens'][1]:>15}{sec:>10.4f}")
    t = totals["retry"]
    altered = sum(rows["once"][k]["both"] != rows["retry"][k]["both"] for k in second)
    print(f"{len(second)} second calls used {t['extraTokens']} tokens in {sum(second.values()):.4f} s.")
    print(f"Pass outcomes changed on {altered} of these pairs.")
    print("\nRoute matched the recorded rules-only answer on all 20 pairs.")
    print("Route missed " + ", ".join(totals["route"]["failed"]) + ".")
    print("Widths are recorded measurements. This script does not render text.")
    print(f"Only the reported maximum was available for {summary_only['lead']} lead"
          f" and {summary_only['once']} first-call pairs.")
    print("All item scores, reported totals and paired changes agree.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", nargs="?", type=Path, default=Path(__file__).resolve().parent / "data")
    try:
        display(*verify(parser.parse_args().data_dir))
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, OverflowError) as exc:
        parser.exit(1, f"Verification failed. {exc}\n")
