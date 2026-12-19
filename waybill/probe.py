import difflib
import functools
import http.client
import json
import os
import re
import socket
import time
from pathlib import Path

from PIL import ImageFont

p = Path(__file__).parent
fonts = [ImageFont.truetype(str(p / "Outfit.ttf"), 22), None]
fonts[0].set_variation_by_name("SemiBold")
CJK = r"[\u3400-\u9fff]"


@functools.lru_cache(None)
def pixels(s):
    groups = re.findall(r"[\u3400-\u9fff]+|[^\u3400-\u9fff]+", s)
    if re.search(CJK, s) and fonts[1] is None:
        path = os.getenv("WAYBILL_CJK_FONT", "/System/Library/Fonts/STHeiti Medium.ttc")
        if not Path(path).is_file():
            raise RuntimeError("Set WAYBILL_CJK_FONT to a local CJK font file")
        fonts[1] = ImageFont.truetype(path, 22)
    return round(sum(fonts[bool(re.match(CJK, g))].getlength(g) for g in groups), 3)


B = 180


def fit(s):
    return pixels(s) <= B


def trim(s, ends=False):
    if fit(s):
        return s
    for i in range(len(s) - 1, 0, -1):
        item = (
            (s[: (i + 1) // 2].rstrip() + "…" + s[len(s) - i // 2 :].lstrip())
            if ends
            else s[:i].rstrip() + "…"
        )
        if fit(item):
            return item
    return "…"


shorthand = {
    "street": "St",
    "avenue": "Ave",
    "parkway": "Pkwy",
    "road": "Rd",
    "boulevard": "Blvd",
    "station": "Stn",
    "center": "Ctr",
    "central": "Ctrl",
    "university": "Univ",
    "square": "Sq",
    "terminal": "T",
    "international": "Intl",
    "drive": "Dr",
    "north": "N",
    "south": "S",
    "west": "W",
    "east": "E",
    "airport": "Arpt",
    "express": "Exp",
    "hospital": "Hosp",
    "building": "Bldg",
    "mount": "Mt",
}


def shorten(s):
    return re.sub(r"[a-zA-Z]+", lambda m: shorthand.get(m[0].lower(), m[0]), s)


def diff(s, other):
    if fit(s):
        return s
    iscn = bool(re.search(CJK, s))
    sep = "" if iscn else " "
    split = lambda x: re.findall(r"[A-Za-z\d]+|[\u3400-\u9fff]", x)
    orig = split(s)
    o = split(other)
    same = set()
    for a, b, n in difflib.SequenceMatcher(
        None, orig, o, autojunk=False
    ).get_matching_blocks():
        same.update(range(a, a + n))
    # Greedily keep the differences, then the first shared words, then the rest.
    keep = []
    words = orig[:]
    for i in sorted(range(len(orig)), key=lambda i: (i in same, i)):
        test = sorted([*keep, i])
        full = sep.join(words[j] for j in test)
        if fit(full):
            keep = test
        elif fit(shorten(full)):
            words = [shorten(w) if j in test else w for j, w in enumerate(words)]
            keep = test
    return sep.join(words[j] for j in keep) or trim(s, True)


SOCKET = None


class Private(http.client.HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(SOCKET)


schema = {
    "type": "object",
    "properties": {k: {"type": "string"} for k in "ab"},
    "required": ["a", "b"],
    "additionalProperties": False,
}


def ask(inputs, history):
    sys = 'You abbreviate transit destination names for a tiny screen. Preserve a place shared by the pair and the specific stop or branch that makes each unique. Keep the language. Never add a place or translate. Remove generic words if helpful. Use at most 8 Chinese characters or about 14 Latin letters including spaces. Output only {"a":"...","b":"..."}. Short names should be unchanged.'
    messages = [
        {"role": "system", "content": sys},
        {"role": "user", "content": json.dumps(inputs, ensure_ascii=False)},
        *history,
    ]
    req = {
        "model": "qwen2.5-0.5b-instruct",
        "messages": messages,
        "temperature": 0,
        "seed": 1,
        "max_tokens": 95,
        "response_format": {"type": "json_object", "schema": schema},
    }
    con = Private("localhost", timeout=40)
    start = time.monotonic()
    con.request(
        "POST",
        "/v1/chat/completions",
        json.dumps(req).encode(),
        {"Content-Type": "application/json"},
    )
    r = con.getresponse()
    data = json.load(r)
    con.close()
    if r.status != 200:
        raise ValueError(str(data)[:240])
    c = data["choices"][0]
    try:
        ans = json.loads(c["message"]["content"])
    except (json.JSONDecodeError, TypeError):
        ans = {"a": "", "b": ""}
    return {
        "answer": ans,
        "raw": c["message"]["content"],
        "finish": c["finish_reason"],
        "tokens": data["usage"],
        "sec": round(time.monotonic() - start, 4),
    }


def measure(answer):
    a, b = [answer[k] for k in "ab"]
    return {
        "width_px": {k: pixels(v) for k, v in answer.items()},
        "same": a.casefold() == b.casefold(),
        "ok": bool(a.strip() and b.strip() and a != b and fit(a) and fit(b)),
    }
