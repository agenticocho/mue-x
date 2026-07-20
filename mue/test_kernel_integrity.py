"""MUE — Kernel Integrity Verification Script.

Proves that the kernel-integrity layer seals and verifies the REAL kernel
module files (evo/dna/mutator.py, evo/dna/genome.py, evo/dna/inspector.py,
evo/evolution/solidify.py) rather than non-existent genes/{name}.py files.

Read-only against the repo checkout (no mutation, no temp dir). Run from the
repo root:  python mue/test_kernel_integrity.py
"""
import sys
sys.path.insert(0, ".")

from pathlib import Path

from mue.evo.dna.genome import Genome, KERNEL_FILES, KERNEL_HASHES

ROOT = Path("mue")  # the mue/ package dir; cwd = repo root


def _sealed_genome() -> Genome:
    KERNEL_HASHES.clear()
    g = Genome(ROOT)
    g.seal_kernel()
    return g


def test_seal_populates_four_hashes():
    """seal_kernel() must hash all 4 real kernel files."""
    g = _sealed_genome()
    print("  KERNEL_FILES:", KERNEL_FILES)
    print("  KERNEL_HASHES sealed:", {k: v[:12] for k, v in KERNEL_HASHES.items()})
    assert len(KERNEL_HASHES) == 4, f"expected 4 sealed, got {len(KERNEL_HASHES)}"
    for name, relpath in KERNEL_FILES.items():
        assert (ROOT / relpath).exists(), f"kernel file missing: {relpath}"
        assert name in KERNEL_HASHES, f"{name} not sealed"
    print("  seal_kernel populates 4 hashes: PASS")
    return True


def test_verify_intact_on_clean_repo():
    """verify_kernel() must report intact on an untampered checkout."""
    g = _sealed_genome()
    intact, violations = g.verify_kernel()
    print(f"  verify_kernel intact={intact} violations={violations}")
    assert intact and not violations, "fresh checkout must verify intact"
    print("  verify_kernel intact on clean repo: PASS")
    return True


def test_is_kernel_intact_kernel_and_non_kernel():
    """is_kernel_intact() True for kernel names and non-kernel names."""
    g = _sealed_genome()
    for name in KERNEL_FILES:
        assert g.is_kernel_intact(name) is True, f"{name} should be intact"
    # Non-kernel gene names are unprotected -> always True
    assert g.is_kernel_intact("communication") is True
    assert g.is_kernel_intact("does_not_exist") is True
    print("  is_kernel_intact True for kernel + non-kernel names: PASS")
    return True


def run_all():
    results = {}
    tests = [
        ("seal_populates_four_hashes", test_seal_populates_four_hashes),
        ("verify_intact_on_clean_repo", test_verify_intact_on_clean_repo),
        ("is_kernel_intact_kernel_and_non_kernel", test_is_kernel_intact_kernel_and_non_kernel),
    ]
    print("=" * 60)
    print("KERNEL INTEGRITY VERIFICATION")
    print("=" * 60)
    for name, fn in tests:
        try:
            results[name] = bool(fn())
        except Exception as e:
            print(f"  {name}: FAILED ({e})")
            results[name] = False

    print("\n" + "=" * 60)
    print("FINAL VERDICT")
    print("=" * 60)
    for name, passed in results.items():
        print(f"  {name}: [{'PASS' if passed else 'FAIL'}]")
    all_pass = all(results.values())
    print(f"\n  OVERALL: {'ALL TESTS PASS' if all_pass else 'SOME TESTS FAILED'}")
    return all_pass


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
