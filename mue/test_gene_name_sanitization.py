"""Verify gene-name sanitization blocks path traversal in mutation write paths.

Regression guard for the audit finding that `Genome.mutate_gene("../escaped", ...)`
wrote a file OUTSIDE `genes/`. All tests use temp dirs; no network, no mutation
of repo source. Runnable directly (`python mue/test_gene_name_sanitization.py`)
and via pytest.
"""
import os
import sys
import tempfile
import pathlib

# Ensure the repo root (parent of the `mue` package) is importable.
_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mue.evo.dna.genome import (
    Genome,
    validate_gene_name,
    InvalidGeneNameError,
)

BAD_NAMES = ["../escaped", "foo/bar", "..", "", "a b", "/abs", "..\\evo",
             "../evo/security/guard", ".hidden", "foo.bar"]
GOOD_NAMES = ["test_gene", "communication", "web_scout", "_private", "A1", "x"]


def _fresh_genome():
    d = pathlib.Path(tempfile.mkdtemp(prefix="sanit_"))
    return d, Genome(d)


def test_validate_gene_name_accepts_valid():
    for name in GOOD_NAMES:
        validate_gene_name(name)  # must not raise


def test_validate_gene_name_rejects_invalid():
    for name in BAD_NAMES:
        try:
            validate_gene_name(name)
        except InvalidGeneNameError:
            continue
        raise AssertionError(f"validate_gene_name accepted bad name: {name!r}")


def test_valid_name_still_mutates():
    d, g = _fresh_genome()
    g.mutate_gene("test_gene", "def f():\n    return 1\n", reason="canary")
    assert (d / "genes" / "test_gene.py").exists(), "valid gene was not written"


def test_traversal_rejected_and_writes_nothing():
    d, g = _fresh_genome()
    try:
        g.mutate_gene("../escaped", "def x():\n    return 0\n", reason="traversal")
        raise AssertionError("FAIL: traversal name did not raise")
    except InvalidGeneNameError:
        pass
    assert not (d / "escaped.py").exists(), "FAIL: file written outside genes/"
    assert not (d.parent / "escaped.py").exists(), "FAIL: file written outside genes/"


def test_all_bad_names_rejected_by_mutate():
    d, g = _fresh_genome()
    for bad in BAD_NAMES:
        try:
            g.mutate_gene(bad, "pass\n")
            raise AssertionError(f"FAIL: mutate_gene accepted bad name: {bad!r}")
        except InvalidGeneNameError:
            pass
    # No stray files escaped the genes dir.
    assert not (d / "escaped.py").exists()
    assert not (d.parent / "escaped.py").exists()


def test_bad_names_rejected_by_add_and_remove():
    d, g = _fresh_genome()
    for bad in BAD_NAMES:
        try:
            g.add_gene(bad, "pass\n")
            raise AssertionError(f"FAIL: add_gene accepted bad name: {bad!r}")
        except InvalidGeneNameError:
            pass
        try:
            g.remove_gene(bad)
            raise AssertionError(f"FAIL: remove_gene accepted bad name: {bad!r}")
        except InvalidGeneNameError:
            pass


def test_scan_skips_unsafe_stems():
    d, g = _fresh_genome()
    # A valid gene and a file with an unsafe stem side by side.
    (g.genes_dir / "good.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    (g.genes_dir / "bad name.py").write_text("pass\n", encoding="utf-8")
    count = g.scan()
    assert "good" in g.genes, "valid gene was not scanned"
    assert "bad name" not in g.genes, "unsafe stem was scanned"


def run_all():
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    passed = 0
    failed = 0
    for t in tests:
        try:
            t()
            passed += 1
            print(f"PASS: {t.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL: {t.__name__}: {type(e).__name__}: {e}")
    print(f"\nRESULTS: {passed}/{passed + failed} passed")
    return failed == 0


if __name__ == "__main__":
    ok = run_all()
    sys.exit(0 if ok else 1)
