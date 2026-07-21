"""Tests for atomic file writes (patch #6).

Runnable directly: `python mue/test_atomic_writes.py`. No network, no model
download, no autonomous/evolution loops — pure filesystem behavior.
"""

import os
import sys
import tempfile
import pathlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mue.evo.dna.genome import _atomic_write_text, Genome


def test_atomic_write_basic():
    """Content is written and readable; no leftover temp files remain."""
    d = pathlib.Path(tempfile.mkdtemp(prefix="p6_basic_"))
    p = d / "x.py"
    _atomic_write_text(p, "def f():\n    return 1\n")
    assert p.read_text(encoding="utf-8").startswith("def f")
    assert not list(d.glob(".*.tmp")), "leftover temp files after write"


def test_atomic_write_overwrite():
    """Overwriting replaces content atomically and leaves no temp residue."""
    d = pathlib.Path(tempfile.mkdtemp(prefix="p6_over_"))
    p = d / "y.py"
    _atomic_write_text(p, "old = 1\n")
    _atomic_write_text(p, "new = 2\n")
    assert p.read_text(encoding="utf-8") == "new = 2\n"
    assert not list(d.glob(".*.tmp")), "leftover temp files after overwrite"


def test_atomic_write_creates_parent_dirs():
    """Missing parent directories are created."""
    d = pathlib.Path(tempfile.mkdtemp(prefix="p6_parent_"))
    p = d / "nested" / "deep" / "z.py"
    _atomic_write_text(p, "value = 3\n")
    assert p.read_text(encoding="utf-8") == "value = 3\n"


def test_atomic_write_cleanup_on_failure():
    """A serialization failure must not leave a temp file behind."""
    d = pathlib.Path(tempfile.mkdtemp(prefix="p6_fail_"))
    p = d / "bad.py"

    # Passing a non-str triggers TypeError inside f.write; helper must re-raise
    # and clean up the temp file.
    raised = False
    try:
        _atomic_write_text(p, object())  # type: ignore[arg-type]
    except Exception:
        raised = True
    assert raised, "expected write of non-str to raise"
    assert not p.exists(), "target should not exist after failed write"
    assert not list(d.glob(".*.tmp")), "temp file must be cleaned up on failure"


def test_genome_mutate_uses_atomic_write():
    """Genome.mutate_gene persists via the atomic helper (no residue)."""
    d = pathlib.Path(tempfile.mkdtemp(prefix="p6_genome_"))
    g = Genome(d)
    g.mutate_gene("test_gene", "def f():\n    return 2\n")
    gene_path = d / "genes" / "test_gene.py"
    assert gene_path.read_text(encoding="utf-8").startswith("def f")
    assert not list((d / "genes").glob(".*.tmp")), "leftover temp files in genes dir"


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(fns)} atomic-write tests passed")


if __name__ == "__main__":
    _run_all()
