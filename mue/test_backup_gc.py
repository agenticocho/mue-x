"""Tests for Genome.gc_backups — bounded backup retention / garbage collection.

Runnable directly:  python mue/test_backup_gc.py
Uses only a temp dir + stdlib; no network, no model download, no agent startup.
"""

import os
import sys
import tempfile
import shutil
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mue.evo.dna.genome import Genome  # noqa: E402


# ── helpers ──────────────────────────────────────────────────────────────
def _fresh_genome() -> tuple[Genome, Path]:
    d = Path(tempfile.mkdtemp(prefix="p9_gc_"))
    return Genome(d), d


def _loop_backup_dir(g: Genome) -> Path:
    """The dir EvolutionLoop._backup_gene writes to: genes/_backup."""
    p = g.genes_dir / "_backup"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _make_backup(backup_dir: Path, gene: str, idx: int, mtime: float) -> Path:
    """Create one backup matching the _backup_gene pattern <gene>_<ts>.py."""
    # Timestamp component must match \d{8}_\d{6}; idx keeps names unique.
    name = f"{gene}_202601{idx:02d}_120000.py"
    path = backup_dir / name
    path.write_text(f"# backup {idx}\n", encoding="utf-8")
    os.utime(path, (mtime, mtime))
    return path


def _count(backup_dir: Path, gene: str) -> int:
    return len(list(backup_dir.glob(f"{gene}_*.py")))


# ── tests ────────────────────────────────────────────────────────────────
def test_missing_dir_is_noop():
    g, d = _fresh_genome()
    try:
        assert g.gc_backups(keep_per_gene=3, max_age_days=None) == 0
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_keep_per_gene_prunes_to_n():
    g, d = _fresh_genome()
    try:
        bdir = _loop_backup_dir(g)
        # Live gene file that must survive untouched.
        g.add_gene("test_gene", "def f():\n    return 1\n")
        live = g.genes_dir / "test_gene.py"
        live_before = live.read_text(encoding="utf-8")

        for i in range(10):
            _make_backup(bdir, "test_gene", i, mtime=1_000_000 + i)

        assert _count(bdir, "test_gene") == 10
        removed = g.gc_backups(keep_per_gene=3, max_age_days=None)
        assert removed == 7, removed
        assert _count(bdir, "test_gene") == 3

        # Live file untouched and correct.
        assert live.exists()
        assert live.read_text(encoding="utf-8") == live_before

        # The 3 kept are the newest (highest mtime → highest idx).
        remaining = sorted(p.stat().st_mtime for p in bdir.glob("test_gene_*.py"))
        assert remaining == [1_000_007, 1_000_008, 1_000_009], remaining
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_idempotent_second_call_removes_zero():
    g, d = _fresh_genome()
    try:
        bdir = _loop_backup_dir(g)
        for i in range(10):
            _make_backup(bdir, "test_gene", i, mtime=1_000_000 + i)
        assert g.gc_backups(keep_per_gene=3, max_age_days=None) == 7
        assert g.gc_backups(keep_per_gene=3, max_age_days=None) == 0
        assert _count(bdir, "test_gene") == 3
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_max_age_removes_old():
    g, d = _fresh_genome()
    try:
        bdir = _loop_backup_dir(g)
        now = os.path.getmtime(bdir)
        # 2 recent, 2 ancient (well beyond 30 days).
        _make_backup(bdir, "test_gene", 0, mtime=now)
        _make_backup(bdir, "test_gene", 1, mtime=now)
        old = 40 * 86400
        _make_backup(bdir, "test_gene", 2, mtime=now - old)
        _make_backup(bdir, "test_gene", 3, mtime=now - old)

        # keep_per_gene high so only the age rule fires.
        removed = g.gc_backups(keep_per_gene=100, max_age_days=30)
        assert removed == 2, removed
        assert _count(bdir, "test_gene") == 2
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_per_gene_isolation_and_live_untouched():
    g, d = _fresh_genome()
    try:
        bdir = _loop_backup_dir(g)
        g.add_gene("alpha", "x = 1\n")
        g.add_gene("beta", "y = 2\n")
        for i in range(6):
            _make_backup(bdir, "alpha", i, mtime=2_000_000 + i)
        for i in range(4):
            _make_backup(bdir, "beta", i, mtime=3_000_000 + i)

        removed = g.gc_backups(keep_per_gene=2, max_age_days=None)
        assert removed == (6 - 2) + (4 - 2) == 6, removed
        assert _count(bdir, "alpha") == 2
        assert _count(bdir, "beta") == 2
        # Live gene files survive.
        assert (g.genes_dir / "alpha.py").exists()
        assert (g.genes_dir / "beta.py").exists()
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_pipeline_bak_pattern_also_gc():
    g, d = _fresh_genome()
    try:
        bdir = g.genes_dir / ".backups"
        bdir.mkdir(parents=True, exist_ok=True)
        for ts in range(1, 8):
            p = bdir / f"test_gene_{ts}.bak"
            p.write_text("old\n", encoding="utf-8")
            os.utime(p, (1_000_000 + ts, 1_000_000 + ts))
        removed = g.gc_backups(keep_per_gene=3, max_age_days=None)
        assert removed == 4, removed
        assert len(list(bdir.glob("*.bak"))) == 3
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failures = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            failures += 1
            print(f"FAIL {t.__name__}: {e}")
        except Exception as e:  # noqa: BLE001
            failures += 1
            print(f"ERROR {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    return failures


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
