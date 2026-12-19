import threading
from contextlib import contextmanager

import sentry_sdk as sdk

MODEL = "qwen2.5-0.5b-instruct"
PROVIDER = "llama.cpp"
ACTION = ("invoke_agent", "chat", "execute_tool")
ALLOWED = {
    "sentry.platform",
    "sentry.segment.name.source",
    "gen_ai.conversation.id",
    "sentry.op",
    "sentry.origin",
    "sentry.segment.id",
    "sentry.segment.name",
    "sentry.sdk.name",
    "sentry.sdk.version",
    "sentry.trace_lifecycle",
    "sentry.environment",
    "gen_ai.operation.name",
    "gen_ai.provider.name",
    "gen_ai.agent.name",
    "gen_ai.tool.name",
    "gen_ai.request.model",
    "gen_ai.response.model",
    "gen_ai.usage.input_tokens",
    "gen_ai.usage.output_tokens",
    "gen_ai.usage.total_tokens",
    "sign.case",
    "sign.policy",
    "sign.round",
    "sign.fits",
    "sign.longer_px",
    "sign.selection",
    "sign.candidates",
}
KEYS = {
    "trace_id",
    "span_id",
    "parent_span_id",
    "name",
    "status",
    "is_segment",
    "start_timestamp",
    "end_timestamp",
    "attributes",
}


def clean(span, hint):
    result = {k: v for k, v in span.items() if k in KEYS}
    result["attributes"] = {k: v for k, v in span["attributes"].items() if k in ALLOWED}
    return result


class Local(sdk.Transport):
    def __init__(self, options):
        super().__init__(options)
        self.captured = []
        self.lock = threading.RLock()

    def capture_envelope(self, envelope):
        with self.lock:
            self.captured.append(envelope.serialize())


def begin(dsn=""):
    """Offline by default. Enable just the span transport with an explicit DSN."""
    extra = {} if dsn else {"transport": Local(None)}
    sdk.init(
        dsn=dsn,
        environment="synthetic",
        default_integrations=False,
        auto_enabling_integrations=False,
        traces_sample_rate=1.0,
        before_send_span=clean,
        send_client_reports=False,
        **extra,
    )
    local = sdk.get_client().transport
    if not dsn and not isinstance(local, Local):
        raise RuntimeError("Local transport required")
    return local


@contextmanager
def span(op, name, agent, extra=None):
    assert op in ACTION
    if op == "invoke_agent":
        turn = "waybill-" + extra["sign.case"].lower() + "-" + extra["sign.policy"]
        sdk.get_current_scope().set_conversation_id(turn)
    a = {
        "sentry.op": "gen_ai." + op,
        "gen_ai.operation.name": op,
        "gen_ai.provider.name": PROVIDER,
        "gen_ai.agent.name": agent,
    }
    a["gen_ai.conversation.id"] = sdk.get_current_scope().get_conversation_id()
    if op == "chat":
        a["gen_ai.request.model"] = MODEL
    if op == "execute_tool":
        a["gen_ai.tool.name"] = name
    if extra:
        a.update(extra)
    with sdk.start_span(name=op + " " + name, attributes=a) as s:
        yield s


def token_fields(s, tokens):
    s.set_attribute("gen_ai.response.model", MODEL)
    for name, key in [
        ("input", "prompt"),
        ("output", "completion"),
        ("total", "total"),
    ]:
        s.set_attribute(
            "gen_ai.usage." + name + "_tokens", int(tokens[key + "_tokens"])
        )
