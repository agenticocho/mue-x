"""Tests: SecurityGuard is wired into the LLM-DNA mutation pipeline.

Regression cover for Patch #5 — LLMDNAMutator.improve_gene previously built
SelfModificationPipeline WITHOUT security_guard/genome, so _stage_replace's
protected-path check was silently skipped. These tests assert the guard is now
carried end-to-end and that a write the guard would block is blocked.

Runnable directly:  python mue/test_llm_dna_security.py
No network, no model download, stdlib only.
"""

import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from mue.evo.dna.genome import Genome
from mue.evo.security import guard as guard_mod
from mue.evo.security.guard import SecurityGuard
from mue.evo.llm_dna.mutator import LLMDNAMutator
from mue.evo.personality import Persona
from mue.evo.self_modification import SelfModificationPipeline


class _Tools:
    history: list = []


class _Mem:
    pass


def _fresh(prefix="p5_"):
    d = pathlib.Path(tempfile.mkdtemp(prefix=prefix))
    g = Genome(d)
    g.mutate_gene("test_gene", "def f():\n    return 1\n")
    sec = SecurityGuard(d)
    mut = LLMDNAMutator(g, _Tools(), _Mem(), Persona(name="Mue"), security=sec)
    return d, g, sec, mut


def _fake_llm(prompt, system=None, json_mode=False):
    return {
        "modified_source": "def f():\n    return 2\n",
        "reasoning": "increment",
        "confidence": 0.5,
    }


def test_mutator_stores_security():
    _d, _g, sec, mut = _fresh()
    assert mut.security is sec


def test_improve_gene_builds_pipeline_with_guard():
    """improve_gene must construct the pipeline carrying the guard + genome."""
    _d, g, sec, mut = _fresh()

    captured = {}
    real_init = SelfModificationPipeline.__init__

    def spy_init(self, genes_dir, security_guard=None, genome=None):
        captured["security_guard"] = security_guard
        captured["genome"] = genome
        real_init(self, genes_dir, security_guard=security_guard, genome=genome)

    SelfModificationPipeline.__init__ = spy_init
    try:
        m = mut.improve_gene("test_gene", _fake_llm)
    finally:
        SelfModificationPipeline.__init__ = real_init

    assert captured.get("security_guard") is sec
    assert captured.get("genome") is g
    assert m is not None and m.applied is True


def test_pipeline_carries_security():
    _d, g, sec, _mut = _fresh()
    p = SelfModificationPipeline(g.genes_dir, security_guard=sec, genome=g)
    assert p.security is sec


def test_guard_blocks_protected_write_via_pipeline():
    """A write the guard would block must be blocked at the replace stage."""
    _d, g, sec, _mut = _fresh()
    p = SelfModificationPipeline(g.genes_dir, security_guard=sec, genome=g)

    gene_path = g.genes_dir / "test_gene.py"
    rel = str(gene_path.relative_to(sec.work_dir))

    original = guard_mod.PROTECTED_PATHS
    guard_mod.PROTECTED_PATHS = original | {rel}
    try:
        assert sec.allow_write(gene_path, "def f():\n    return 2\n") is False

        from mue.evo.self_modification.pipeline import PipelineResult
        result = PipelineResult(gene_name="test_gene", source_before="def f():\n    return 1\n")
        result.source_after = "def f():\n    return 2\n"
        stage = p._stage_replace(result)
        assert stage.passed is False
        assert "Security guard blocked" in stage.error
        # File must remain unchanged after a blocked write.
        assert gene_path.read_text(encoding="utf-8") == "def f():\n    return 1\n"
    finally:
        guard_mod.PROTECTED_PATHS = original


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
