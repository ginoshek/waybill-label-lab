import json
import time

import probe
from spans import MODEL, span, token_fields


def measure(pair, agent):
    with span("execute_tool", "measure_pair", agent) as s:
        m = probe.measure(pair)
        s.set_attribute("sign.fits", m["ok"])
        s.set_attribute("sign.longer_px", round(max(m["width_px"].values())))
        return m


def model(pair, history, agent, n):
    with span("chat", MODEL, agent, {"sign.round": n}) as s:
        r = probe.ask(pair, history)
        token_fields(s, r["tokens"])
        return r


def run(pair, case):
    agent = "WaybillRetry"
    started = time.monotonic()
    calls = []
    with span(
        "invoke_agent", agent, agent, {"sign.case": case, "sign.policy": "retry"}
    ) as t:
        answer = pair
        current = measure(pair, agent)
        if not current["ok"]:
            x = model(pair, [], agent, 1)
            calls.append(x)
            answer = x["answer"]
            current = measure(answer, agent)
            if not current["ok"]:
                msg = (
                    "Measured "
                    + json.dumps(current)
                    + ". Shorten to at most 180 px EACH. Keep the different branch in each. Keep the shared place. Return the pair."
                )
                y = model(
                    pair,
                    [
                        {"role": "assistant", "content": x["raw"]},
                        {"role": "user", "content": msg},
                    ],
                    agent,
                    2,
                )
                calls.append(y)
                answer = y["answer"]
                current = measure(answer, agent)
        t.set_attribute("sign.fits", current["ok"])
        t.set_attribute("sign.longer_px", round(max(current["width_px"].values())))
        elapsed = time.monotonic() - started
    return {
        "case": case,
        "policy": "retry",
        "trace": t.trace_id,
        "answer": answer,
        "measured": current,
        "calls": calls,
        "elapsed": elapsed,
    }
