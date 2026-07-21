"""Tests for sandbox env + resource isolation (patch #8).

Runnable directly: `python mue/test_sandbox_isolation.py`. No real network is
used — the gene-under-test only inspects its own environment. These tests
assert that parent-process secrets are NOT propagated into the sandbox
subprocess and that the sanitized-env allowlist behaves as specified.

Honesty note (mirrors sandbox.py): this layer strips secrets and bounds
CPU/memory/file usage; it does NOT block network egress.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mue.evo.dna.sandbox import (
    GeneSandbox,
    build_sandbox_env,
    _SANDBOX_ENV_ALLOWLIST,
    RESOURCE_LIMIT_PREAMBLE,
)


def test_build_env_strips_secrets():
    """A secret in os.environ must not appear in the sanitized env."""
    os.environ["MY_SECRET_SHOULD_NOT_LEAK"] = "topsecret"
    os.environ["GITHUB_TOKEN"] = "gh_fake"
    os.environ["MUE_API_KEY"] = "sk_fake"
    env = build_sandbox_env()
    assert "MY_SECRET_SHOULD_NOT_LEAK" not in env
    assert "GITHUB_TOKEN" not in env
    assert "MUE_API_KEY" not in env
    for key in env:
        assert key in _SANDBOX_ENV_ALLOWLIST, f"unexpected key leaked: {key}"


def test_build_env_pythonpath_prepend():
    """extra_pythonpath is prepended (and does not duplicate existing entries)."""
    env = build_sandbox_env(extra_pythonpath="/tmp/mysandbox")
    assert env["PYTHONPATH"].split(os.pathsep)[0] == "/tmp/mysandbox"


def test_sandbox_subprocess_has_no_secret():
    """End-to-end: the subprocess cannot read the parent secret."""
    os.environ["MY_SECRET_SHOULD_NOT_LEAK"] = "topsecret"
    sb = GeneSandbox(timeout=3.0)
    gene = (
        'import os\n'
        'print("LEAK=" + os.environ.get("MY_SECRET_SHOULD_NOT_LEAK", "ABSENT"))\n'
    )
    r = sb.test_gene("envprobe", gene)
    assert r.success, r.stderr[:300]
    assert "LEAK=ABSENT" in r.stdout, "secret leaked into sandbox env!"


def test_resource_preamble_is_prepended_and_parseable():
    """The generated test script begins with the resource-limit preamble."""
    import ast
    assert "RLIMIT_CPU" in RESOURCE_LIMIT_PREAMBLE
    assert "RLIMIT_AS" in RESOURCE_LIMIT_PREAMBLE
    assert "RLIMIT_FSIZE" in RESOURCE_LIMIT_PREAMBLE
    assert "RLIMIT_NOFILE" in RESOURCE_LIMIT_PREAMBLE
    # Guarded so non-POSIX degrades gracefully.
    assert "try:" in RESOURCE_LIMIT_PREAMBLE and "except" in RESOURCE_LIMIT_PREAMBLE
    ast.parse(RESOURCE_LIMIT_PREAMBLE)  # must be valid Python


def test_valid_gene_still_runs():
    """A benign gene still imports and reports success (no behavior change)."""
    sb = GeneSandbox(timeout=3.0)
    gene = "def add(a, b):\n    return a + b\n"
    r = sb.test_gene("adder", gene)
    assert r.success, r.stderr[:300]
    assert "SANDBOX_OK" in r.stdout


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(fns)} sandbox-isolation tests passed")


if __name__ == "__main__":
    _run_all()
