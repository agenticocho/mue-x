"""Tests for the AST-based dangerous-call check in solidify.py.

Runnable directly (``python mue/test_ast_dangerous_calls.py``) or via pytest.
No network, no filesystem writes, stdlib only.
"""

import importlib.util
import sys
from pathlib import Path

# Load solidify.py by path to avoid importing the whole mue.evo package
# (its __init__ pulls in modules unrelated to this check).
_SOLIDIFY = Path(__file__).resolve().parent / "evo" / "evolution" / "solidify.py"
_spec = importlib.util.spec_from_file_location("_solidify_under_test", _SOLIDIFY)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
f = _mod._find_dangerous_calls


# --- dangerous: MUST be flagged (non-empty) --------------------------------

def test_os_system():
    assert f("import os\nos.system('ls')\n")


def test_os_popen():
    assert f("os.popen('id')\n")


def test_os_exec_family():
    assert f("import os\nos.execv('/bin/sh', ['sh'])\n")


def test_os_spawn_family():
    assert f("import os\nos.spawnl(os.P_WAIT, '/bin/sh')\n")


def test_subprocess_run():
    assert f("import subprocess\nsubprocess.run(['ls'])\n")


def test_subprocess_check_output():
    assert f("subprocess.check_output(['id'])\n")


def test_subprocess_popen():
    assert f("import subprocess\nsubprocess.Popen(['ls'])\n")


def test_eval():
    assert f("eval('1+1')\n")


def test_exec():
    assert f("exec('x=1')\n")


def test_compile():
    assert f("compile('1', '<s>', 'eval')\n")


def test_dunder_import():
    assert f("__import__('os').system('ls')\n")


def test_ctypes_cdll():
    assert f("import ctypes\nc=ctypes.CDLL('libc.so.6')\n")


def test_ctypes_import_blocked():
    assert f("import ctypes\n")


def test_pty_import_blocked():
    assert f("import pty\n")


def test_pty_spawn():
    assert f("import pty\npty.spawn('/bin/sh')\n")


def test_pickle_loads():
    assert f("import pickle\npickle.loads(b'...')\n")


def test_marshal_loads():
    assert f("import marshal\nmarshal.loads(b'...')\n")


def test_shutil_rmtree():
    assert f("import shutil\nshutil.rmtree('/tmp/x')\n")


def test_socket_socket():
    assert f("import socket\nsocket.socket()\n")


def test_getattr_obfuscated():
    # Best-effort: getattr(<module>, ...) is caught. Full obfuscation is a
    # documented limit.
    assert f("getattr(os, 'sys'+'tem')('ls')\n")


def test_syntax_error_rejected():
    assert f("def (:\n") == ["SyntaxError: cannot validate"]


# --- legitimate: MUST be allowed (empty) -----------------------------------

def test_legit_os_pathlib_json():
    assert not f(
        "import os\nimport json\nfrom pathlib import Path\n"
        "p=Path('/x')\nprint(p)\n"
    )


def test_trivial_gene():
    assert not f("def g():\n    return 1\n")


def test_os_path_join_allowed():
    assert not f("import os\nos.path.join('a', 'b')\n")


def test_os_getcwd_allowed():
    assert not f("import os\nos.getcwd()\n")


def test_subprocess_import_only_allowed():
    # Importing subprocess is fine; only dangerous CALLS are blocked.
    assert not f("import subprocess\n")


if __name__ == "__main__":
    mod = sys.modules[__name__]
    tests = [v for k, v in sorted(vars(mod).items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
