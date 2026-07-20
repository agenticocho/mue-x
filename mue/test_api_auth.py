"""Tests for bearer-token auth on the MUE-X REST API.

Runnable directly:  python mue/test_api_auth.py
No network required — uses FastAPI's in-process TestClient when available,
otherwise falls back to skipping the HTTP-level checks with a note.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mue.api import create_app

TOKEN = "secret123"

try:
    from starlette.testclient import TestClient
    _HAVE_TESTCLIENT = True
except ImportError:  # pragma: no cover
    _HAVE_TESTCLIENT = False


def _skip(name):
    print(f"SKIP {name}: TestClient unavailable")


def test_health_open_when_protected():
    """/api/health is reachable with no auth even when a token is set."""
    app = create_app(token=TOKEN)
    if not _HAVE_TESTCLIENT:
        return _skip("test_health_open_when_protected")
    c = TestClient(app)
    r = c.get("/api/health")
    assert r.status_code == 200, r.status_code
    assert r.json() == {"ok": True, "authenticated": True}, r.json()


def test_protected_route_without_token_401():
    app = create_app(token=TOKEN)
    if not _HAVE_TESTCLIENT:
        return _skip("test_protected_route_without_token_401")
    c = TestClient(app)
    r = c.get("/api/genes")
    assert r.status_code == 401, r.status_code


def test_protected_route_wrong_token_401():
    app = create_app(token=TOKEN)
    if not _HAVE_TESTCLIENT:
        return _skip("test_protected_route_wrong_token_401")
    c = TestClient(app)
    r = c.get("/api/genes", headers={"Authorization": "Bearer wrong"})
    assert r.status_code == 401, r.status_code


def test_protected_route_correct_token_200():
    app = create_app(token=TOKEN)
    if not _HAVE_TESTCLIENT:
        return _skip("test_protected_route_correct_token_200")
    c = TestClient(app)
    r = c.get("/api/genes", headers={"Authorization": f"Bearer {TOKEN}"})
    assert r.status_code == 200, r.status_code


def test_open_mode_serves_without_token():
    """token=None keeps the API open (backwards compatible)."""
    app = create_app(token=None)
    if not _HAVE_TESTCLIENT:
        return _skip("test_open_mode_serves_without_token")
    c = TestClient(app)
    r = c.get("/api/health")
    assert r.status_code == 200, r.status_code
    assert r.json() == {"ok": True, "authenticated": False}, r.json()
    r2 = c.get("/api/genes")
    assert r2.status_code == 200, r2.status_code


def test_create_app_returns_app_and_health_registered():
    """Works even without TestClient: token wiring returns an app w/ /api/health."""
    app = create_app(token="x")
    assert app is not None
    paths = {getattr(r, "path", None) for r in app.routes}
    assert "/api/health" in paths, paths


def _run():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e}")
    if not _HAVE_TESTCLIENT:
        print("NOTE: TestClient unavailable — HTTP-level checks were skipped.")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_run())
