import re
import time

import pick
import probe
from before import measure, model
from spans import span

AGENT = "WaybillRoute"
GENERIC = {
    "transit",
    "transitway",
    "road",
    "street",
    "avenue",
    "station",
    "platform",
    "center",
    "centre",
    "square",
    "stop",
    "express",
    "terminal",
    "central",
    "and",
    "the",
    "of",
    "city",
    "exchange",
    "interchange",
    "depot",
    "gate",
    "entrance",
    "exit",
    "approach",
    "rail",
    "route",
    "bus",
    "line",
}
EXPAND = {abbreviation.lower(): word for word, abbreviation in probe.shorthand.items()}


def tokens(s):
    return [EXPAND.get(t, t) for t in pick.words(s)]


def shrink(text):
    # Try whole-word edits before allowing a partial word on the display.
    if probe.fit(text):
        return text
    if re.search(probe.CJK, text):
        for old, new in [
            ("长途客运中心站", "客运站"),
            ("公交枢纽总站", "公交站"),
            ("国际机场", "机场"),
            ("公共交通", "公交"),
            ("人民医院", "医院"),
        ]:
            text = text.replace(old, new)
        return text
    return probe.shorten(text)


def core(a, b):
    s = shrink(a)
    if probe.fit(s):
        return s
    if re.search(probe.CJK, a):
        return probe.diff(s, shrink(b))
    terms = a.split()
    raw = set(tokens(a))
    other = set(tokens(b))
    unique = raw - other

    def weight(i):
        items = set(tokens(terms[i]))
        return (bool(unique & items), bool(items - GENERIC), -i)

    chosen = []
    text = terms[:]
    for i in sorted(range(len(terms)), key=weight, reverse=True):
        idx = sorted(chosen + [i])
        for short in [False, True]:
            proposal = [shrink_word(text[j]) if short else text[j] for j in idx]
            if probe.fit(" ".join(proposal)):
                for j, word in zip(idx, proposal):
                    text[j] = word
                chosen = idx
                break
    return " ".join(text[i] for i in chosen) or probe.trim(a, True)


def shrink_word(word):
    return probe.shorten(word)


def build(pair):
    functions = {
        "lead": lambda s, o: probe.trim(s),
        "edges": lambda s, o: probe.trim(s, True),
        "abbrev": lambda s, o: (
            probe.trim(probe.shorten(s), True) if not probe.fit(s) else s
        ),
        "diff": probe.diff,
        "core": core,
    }
    return {
        name: {k: fn(pair[k], pair[other]) for k, other in ("ab", "ba")}
        for name, fn in functions.items()
    }


def quality(pair, item, label):
    x, y = (set(tokens(pair[k])) for k in "ab")
    a, b = (set(tokens(item[k])) for k in "ab")
    common = a & b & x & y
    left, right = x - y, y - x
    own = bool(a & left) and bool(b & right)
    inverted = bool((a & right) | (b & left))
    all_changes = bool(left and right) and left <= a and right <= b
    confident = bool(common - GENERIC) and all_changes and not inverted
    good = probe.measure(item)
    can_show = good["ok"] and not good["same"] and not inverted
    full = (own and bool(common)) or confident
    rank = (
        confident,
        full,
        own,
        bool(common),
        len(left & a) + len(right & b),
        label == "core",
        len(common - GENERIC),
        len(common),
        label != "once",
    )
    return can_show, confident, rank


def choose(pair, options):
    scored = {k: quality(pair, v, k) for k, v in options.items()}
    usable = [k for k, (ok, _, _) in scored.items() if ok]
    if not usable:
        return "abstain", False
    name = max(usable, key=lambda k: scored[k][2])
    return name, scored[name][1]


def run(pair, case):
    agent = AGENT
    started = time.monotonic()
    calls = []
    with span(
        "invoke_agent", agent, agent, {"sign.case": case, "sign.policy": "route"}
    ) as t:
        m = measure(pair, agent)
        options = {}
        if m["ok"] and not m["same"]:
            selected = "original"
            answer = pair
        else:
            with span("execute_tool", "build_candidates", agent) as z:
                options = build(pair)
                z.set_attribute("sign.candidates", len(options))
            with span("execute_tool", "rank_candidates", agent) as z:
                selected, confident = choose(pair, options)
                z.set_attribute("sign.selection", selected)
            if not confident:
                response = model(pair, [], agent, 1)
                calls.append(response)
                options["once"] = response["answer"]
                with span("execute_tool", "choose_pair", agent) as z:
                    selected, _ = choose(pair, options)
                    z.set_attribute("sign.selection", selected)
            answer = options.get(selected, {"a": "", "b": ""})
            m = measure(answer, agent)
        t.set_attribute("sign.selection", selected)
        t.set_attribute("sign.fits", m["ok"])
        t.set_attribute("sign.longer_px", round(max(m["width_px"].values())))
        elapsed = time.monotonic() - started
    return {
        "case": case,
        "policy": "route",
        "trace": t.trace_id,
        "answer": answer,
        "measured": m,
        "calls": calls,
        "elapsed": elapsed,
        "selected": selected,
        "choices": options,
    }
