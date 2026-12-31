#!/usr/bin/env python3
"""The connect log line never carries credential material.

auth_log_value keeps only a safe scheme name for Authorization/api-key, and
path_log_value keeps only allowlisted query params (model, deployment, intent).

Run: /opt/clawvoice/shim/.venv/bin/python tests/test_auth_log.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import tests.net_guard as net_guard  # noqa: E402

net_guard.install()

from multidict import MultiDict  # noqa: E402

from server import auth_log_value, path_log_value  # noqa: E402

# Built at runtime so secret scanners do not flag inert fixtures.
BEARER_SECRET = "sk-" + "test-sentinel-ABCD"
RAW_KEY = "api-key-" + "sentinel-WXYZ"
QUERY_SECRET = "qs-" + "sentinel-QRST"
SHORT_SECRET = "Z*"
failures = 0


def expect(name: str, cond: bool) -> None:
    global failures
    if cond:
        print(f"ok  {name}")
        return
    print(f"FAIL {name}")
    failures += 1


def no_fragment(secret: str, text: str) -> bool:
    """No 4+ char slice of the secret appears (catches tail/prefix leaks)."""
    return not any(secret[i : i + 4] in text for i in range(len(secret) - 3))


def main() -> int:
    for empty in (None, "", "   ", "\n\t"):
        got = auth_log_value(empty)
        expect(f"empty {empty!r} -> '-'", got == "-")

    bearer = auth_log_value(f"Bearer {BEARER_SECRET}")
    expect("bearer scheme kept, value redacted", bearer == "Bearer [redacted]")
    expect("bearer no secret fragment", no_fragment(BEARER_SECRET, bearer))

    raw = auth_log_value(RAW_KEY)
    expect("raw key redacted", raw == "[redacted]")
    expect("raw key no fragment", no_fragment(RAW_KEY, raw))

    basic = auth_log_value("Basic dXNlcjpwYXNz")
    expect("basic scheme kept, value redacted", basic == "Basic [redacted]")
    expect("basic no fragment", no_fragment("dXNlcjpwYXNz", basic))

    short = auth_log_value(f"Bearer {SHORT_SECRET}")
    expect("short secret redacted", short == "Bearer [redacted]")
    expect("bare short redacted", auth_log_value(SHORT_SECRET) == "[redacted]")

    bad_scheme = auth_log_value(f"{BEARER_SECRET}!x {RAW_KEY}")
    expect("unsafe scheme token not echoed", bad_scheme == "[redacted]")

    injected = auth_log_value(f"Bearer {BEARER_SECRET}\nFAKE api-key=stolen")
    expect("newline not logged", "\n" not in injected and "FAKE" not in injected)
    expect("injected no fragment", no_fragment(BEARER_SECRET, injected))

    # Query strings: the old log line printed request.path_qs verbatim.
    expect("no query -> bare path", path_log_value("/v1/realtime", MultiDict()) == "/v1/realtime")
    safe = path_log_value("/v1/realtime", MultiDict([("model", "gpt-realtime"), ("intent", "transcription")]))
    expect("safe params shown", safe == "/v1/realtime?model=gpt-realtime&intent=transcription")

    secret_q = MultiDict([("model", "gpt-realtime"), ("api-key", QUERY_SECRET), ("key", RAW_KEY), ("token", BEARER_SECRET)])
    got = path_log_value("/openai/realtime", secret_q)
    expect("secret params redacted", got == "/openai/realtime?model=gpt-realtime&[redacted]&[redacted]&[redacted]")
    for name, secret in (("api-key", QUERY_SECRET), ("key", RAW_KEY), ("token", BEARER_SECRET)):
        expect(f"query {name} no fragment", no_fragment(secret, got))
    expect("secret param names hidden", "api-key" not in got and "token" not in got)

    bare_key = path_log_value("/v1/realtime", MultiDict([(QUERY_SECRET, "")]))
    expect("bare secret key name hidden", no_fragment(QUERY_SECRET, bare_key))

    odd = path_log_value("/v1/realtime", MultiDict([("model", "a b\nINJECT")]))
    expect("unsafe safe-key value redacted", odd == "/v1/realtime?model=[redacted]")
    long_value = path_log_value("/v1/realtime", MultiDict([("deployment", "x" * 129)]))
    expect("overlong value redacted", long_value == "/v1/realtime?deployment=[redacted]")
    edge = path_log_value("/v1/realtime", MultiDict([("deployment", "x" * 128)]))
    expect("128-char value kept", edge == "/v1/realtime?deployment=" + "x" * 128)

    print("OK" if not failures else f"{failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
