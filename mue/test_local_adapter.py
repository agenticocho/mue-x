"""Tests for the generic OpenAI-compatible local LLM adapter.

NO NETWORK, NO MODEL, NO SERVER: every test monkeypatches
urllib.request.urlopen. Runnable directly (`python mue/test_local_adapter.py`)
or via pytest.
"""

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

# Make the repo root importable when run directly (python mue/test_local_adapter.py).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mue.evo.llm_dna.local_adapter as la

MODEL = "test-model"  # generic placeholder — no real model, never downloaded.
BASE_URL = "http://127.0.0.1:8080/v1"


class _FakeResp:
    def __init__(self, body: bytes, code: int = 200):
        self._body = body
        self._code = code

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self._body

    def getcode(self):
        return self._code


def _install_urlopen(fn):
    """Replace urlopen; return the original so tests can restore it."""
    original = urllib.request.urlopen
    urllib.request.urlopen = fn
    return original


def _valid_body():
    inner = json.dumps({
        "modified_source": "def f():\n    return 1\n",
        "reasoning": "ok",
        "confidence": 0.9,
    })
    return json.dumps({"choices": [{"message": {"content": inner}}]}).encode()


def test_valid_json_returns_dict_and_builds_request():
    captured = {}

    def fake_urlopen(req, timeout=None):
        captured["url"] = req.full_url
        captured["data"] = req.data.decode()
        captured["headers"] = dict(req.headers)
        return _FakeResp(_valid_body())

    original = _install_urlopen(fake_urlopen)
    try:
        llm_call = la.make_llm_call(BASE_URL, MODEL, api_key="", timeout=10)
        out = llm_call(prompt="improve this", system="you are mue", json_mode=True)
    finally:
        urllib.request.urlopen = original

    assert isinstance(out, dict), out
    assert out.get("modified_source", "").startswith("def f"), out
    assert out.get("confidence") == 0.9, out
    assert "chat/completions" in captured["url"], captured["url"]
    assert "response_format" in captured["data"], captured["data"]
    body = json.loads(captured["data"])
    assert body["model"] == MODEL, body
    assert body["max_tokens"] == 4096, body
    assert body["temperature"] == 0.4, body
    # No API key -> no Authorization header.
    assert not any(k.lower() == "authorization" for k in captured["headers"])


def test_api_key_sets_bearer_header():
    captured = {}

    def fake_urlopen(req, timeout=None):
        captured["headers"] = dict(req.headers)
        return _FakeResp(_valid_body())

    original = _install_urlopen(fake_urlopen)
    try:
        llm_call = la.make_llm_call(BASE_URL, MODEL, api_key="secret-token")
        llm_call(prompt="x", json_mode=True)
    finally:
        urllib.request.urlopen = original

    auth = {k.lower(): v for k, v in captured["headers"].items()}.get("authorization")
    assert auth == "Bearer secret-token", captured["headers"]


def test_json_mode_body_includes_response_format():
    captured = {}

    def fake_urlopen(req, timeout=None):
        captured["data"] = req.data.decode()
        return _FakeResp(_valid_body())

    original = _install_urlopen(fake_urlopen)
    try:
        llm_call = la.make_llm_call(BASE_URL, MODEL)
        llm_call(prompt="x", json_mode=True)
    finally:
        urllib.request.urlopen = original

    body = json.loads(captured["data"])
    assert body.get("response_format") == {"type": "json_object"}, body


def test_reasoning_effort_passed_through_when_set():
    captured = {}

    def fake_urlopen(req, timeout=None):
        captured["data"] = req.data.decode()
        return _FakeResp(_valid_body())

    original = _install_urlopen(fake_urlopen)
    try:
        llm_call = la.make_llm_call(BASE_URL, MODEL, reasoning_effort="high")
        llm_call(prompt="x", json_mode=True)
    finally:
        urllib.request.urlopen = original

    body = json.loads(captured["data"])
    assert body.get("reasoning_effort") == "high", body


def test_reasoning_effort_absent_by_default():
    captured = {}

    def fake_urlopen(req, timeout=None):
        captured["data"] = req.data.decode()
        return _FakeResp(_valid_body())

    original = _install_urlopen(fake_urlopen)
    try:
        llm_call = la.make_llm_call(BASE_URL, MODEL)
        llm_call(prompt="x", json_mode=True)
    finally:
        urllib.request.urlopen = original

    body = json.loads(captured["data"])
    assert "reasoning_effort" not in body, body


def test_empty_model_raises_value_error():
    raised = False
    try:
        la.make_llm_call(BASE_URL, "")
    except ValueError:
        raised = True
    assert raised, "make_llm_call(model='') must raise ValueError"

    raised_none = False
    try:
        la.make_llm_call(BASE_URL, None)
    except ValueError:
        raised_none = True
    assert raised_none, "make_llm_call(model=None) must raise ValueError"


def test_malformed_content_returns_empty_dict():
    def fake_urlopen(req, timeout=None):
        body = json.dumps({"choices": [{"message": {"content": "not json at all"}}]}).encode()
        return _FakeResp(body)

    original = _install_urlopen(fake_urlopen)
    try:
        llm_call = la.make_llm_call(BASE_URL, MODEL)
        out = llm_call(prompt="x", json_mode=True)
    finally:
        urllib.request.urlopen = original
    assert out == {}, out


def test_json_embedded_in_prose_is_extracted():
    def fake_urlopen(req, timeout=None):
        inner = 'Here you go:\n{"modified_source": "def g():\\n    return 2\\n", "confidence": 0.5}\nDone.'
        body = json.dumps({"choices": [{"message": {"content": inner}}]}).encode()
        return _FakeResp(body)

    original = _install_urlopen(fake_urlopen)
    try:
        llm_call = la.make_llm_call(BASE_URL, MODEL)
        out = llm_call(prompt="x", json_mode=True)
    finally:
        urllib.request.urlopen = original
    assert out.get("modified_source", "").startswith("def g"), out


def test_fenced_json_block_is_extracted():
    def fake_urlopen(req, timeout=None):
        inner = 'Sure:\n```json\n{"modified_source": "def h():\\n    return 3\\n"}\n```\n'
        body = json.dumps({"choices": [{"message": {"content": inner}}]}).encode()
        return _FakeResp(body)

    original = _install_urlopen(fake_urlopen)
    try:
        llm_call = la.make_llm_call(BASE_URL, MODEL)
        out = llm_call(prompt="x", json_mode=True)
    finally:
        urllib.request.urlopen = original
    assert out.get("modified_source", "").startswith("def h"), out


def test_http_error_returns_empty_dict():
    def fake_err(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 500, "err", {}, None)

    original = _install_urlopen(fake_err)
    try:
        llm_call = la.make_llm_call(BASE_URL, MODEL)
        out = llm_call(prompt="x", json_mode=True)
    finally:
        urllib.request.urlopen = original
    assert out == {}, out


def test_url_error_returns_empty_dict():
    def fake_err(req, timeout=None):
        raise urllib.error.URLError("connection refused")

    original = _install_urlopen(fake_err)
    try:
        llm_call = la.make_llm_call(BASE_URL, MODEL)
        out = llm_call(prompt="x", json_mode=True)
    finally:
        urllib.request.urlopen = original
    assert out == {}, out


def test_timeout_returns_empty_dict():
    def fake_err(req, timeout=None):
        raise TimeoutError("timed out")

    original = _install_urlopen(fake_err)
    try:
        llm_call = la.make_llm_call(BASE_URL, MODEL)
        out = llm_call(prompt="x", json_mode=True)
    finally:
        urllib.request.urlopen = original
    assert out == {}, out


def test_truncated_response_body_returns_empty_dict():
    def fake_urlopen(req, timeout=None):
        return _FakeResp(b'{"choices":[{"message":{"content":')  # truncated JSON

    original = _install_urlopen(fake_urlopen)
    try:
        llm_call = la.make_llm_call(BASE_URL, MODEL)
        out = llm_call(prompt="x", json_mode=True)
    finally:
        urllib.request.urlopen = original
    assert out == {}, out


def test_truncated_content_json_returns_empty_dict():
    # Valid envelope, but the model's content is an unbalanced/truncated JSON object.
    def fake_urlopen(req, timeout=None):
        inner = '{"modified_source": "def z():'  # never closed
        body = json.dumps({"choices": [{"message": {"content": inner}}]}).encode()
        return _FakeResp(body)

    original = _install_urlopen(fake_urlopen)
    try:
        llm_call = la.make_llm_call(BASE_URL, MODEL)
        out = llm_call(prompt="x", json_mode=True)
    finally:
        urllib.request.urlopen = original
    assert out == {}, out


def test_non_200_status_returns_empty_dict():
    def fake_urlopen(req, timeout=None):
        return _FakeResp(_valid_body(), code=503)

    original = _install_urlopen(fake_urlopen)
    try:
        llm_call = la.make_llm_call(BASE_URL, MODEL)
        out = llm_call(prompt="x", json_mode=True)
    finally:
        urllib.request.urlopen = original
    assert out == {}, out


def test_non_json_mode_wraps_content():
    def fake_urlopen(req, timeout=None):
        body = json.dumps({"choices": [{"message": {"content": "hello world"}}]}).encode()
        return _FakeResp(body)

    original = _install_urlopen(fake_urlopen)
    try:
        llm_call = la.make_llm_call(BASE_URL, MODEL)
        out = llm_call(prompt="x", json_mode=False)
    finally:
        urllib.request.urlopen = original
    assert out == {"content": "hello world"}, out


def _clear_env():
    for k in ("MUE_BASE_URL", "MUE_MODEL", "MUE_API_KEY", "MUE_TIMEOUT",
              "MUE_TEMPERATURE", "MUE_MAX_TOKENS", "MUE_REASONING_EFFORT"):
        os.environ.pop(k, None)


def test_config_none_when_model_unset():
    saved = {k: os.environ.get(k) for k in
             ("MUE_BASE_URL", "MUE_MODEL", "MUE_API_KEY", "MUE_TIMEOUT",
              "MUE_TEMPERATURE", "MUE_MAX_TOKENS", "MUE_REASONING_EFFORT")}
    _clear_env()
    try:
        # Even with a base URL set, no model means no LLM (model-free standalone).
        os.environ["MUE_BASE_URL"] = BASE_URL
        assert la.llm_call_from_config() is None
    finally:
        _clear_env()
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v


def test_config_callable_when_model_set():
    saved = {k: os.environ.get(k) for k in
             ("MUE_BASE_URL", "MUE_MODEL", "MUE_API_KEY", "MUE_TIMEOUT",
              "MUE_TEMPERATURE", "MUE_MAX_TOKENS", "MUE_REASONING_EFFORT")}
    _clear_env()
    os.environ["MUE_BASE_URL"] = BASE_URL
    os.environ["MUE_MODEL"] = MODEL
    try:
        fn = la.llm_call_from_config()
        assert callable(fn)

        # And it actually works end-to-end (no network — monkeypatched).
        def fake_urlopen(req, timeout=None):
            return _FakeResp(_valid_body())

        original = _install_urlopen(fake_urlopen)
        try:
            out = fn(prompt="x", json_mode=True)
        finally:
            urllib.request.urlopen = original
        assert out.get("modified_source", "").startswith("def f"), out
    finally:
        _clear_env()
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v


def test_bad_numeric_env_falls_back_to_defaults():
    saved = {k: os.environ.get(k) for k in
             ("MUE_BASE_URL", "MUE_MODEL", "MUE_TIMEOUT")}
    _clear_env()
    os.environ["MUE_BASE_URL"] = BASE_URL
    os.environ["MUE_MODEL"] = MODEL
    os.environ["MUE_TIMEOUT"] = "not-a-number"
    try:
        fn = la.llm_call_from_config()
        assert callable(fn)  # did not raise despite bad MUE_TIMEOUT
    finally:
        _clear_env()
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v


def test_adversarial_modified_source_is_returned_verbatim():
    """The adapter does NOT filter code — it faithfully returns whatever the
    model proposes. Safety filtering is the pipeline's job, not the adapter's.
    """
    danger = "import os\nos.system('id')\n"

    def fake_urlopen(req, timeout=None):
        inner = json.dumps({"modified_source": danger, "confidence": 0.99})
        body = json.dumps({"choices": [{"message": {"content": inner}}]}).encode()
        return _FakeResp(body)

    original = _install_urlopen(fake_urlopen)
    try:
        llm_call = la.make_llm_call(BASE_URL, MODEL)
        out = llm_call(prompt="x", json_mode=True)
    finally:
        urllib.request.urlopen = original
    assert out.get("modified_source") == danger, out


def test_dangerous_call_flagged_by_ast_check_if_available():
    """IF the AST dangerous-call check is importable on this branch, prove it
    flags the adversarial source the adapter passes through.

    NOTE: `_find_dangerous_calls` lives on a DIFFERENT unmerged branch
    (the AST-dangerous-call-check work), not on this one. When it is not
    importable here, this test is SKIPPED — the adapter alone does NOT prove the
    write-path AST check runs. That integration proof belongs to the other branch.
    """
    try:
        from mue.evo.evolution.solidify import _find_dangerous_calls
    except (ImportError, AttributeError):
        print("  SKIP test_dangerous_call_flagged_by_ast_check_if_available: "
              "_find_dangerous_calls not on this branch (integration proof runs elsewhere)")
        return

    danger = "import os\nos.system('id')\n"
    findings = _find_dangerous_calls(danger)
    assert findings, "AST check should flag os.system(...) in the adversarial source"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failures = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            failures += 1
            print(f"FAIL {t.__name__}: {e}")
        except Exception as e:
            failures += 1
            print(f"ERROR {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    raise SystemExit(1 if failures else 0)
