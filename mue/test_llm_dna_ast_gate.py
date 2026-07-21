"""Regression test: the LLM-DNA write path must be gated by the AST
dangerous-call detector.

These tests drive the REAL SelfModificationPipeline (via LLMDNAMutator) but
mock the HTTP-level call so NO network/model is ever touched. The adapter is
built from env config (MUE_MODEL set), which calls make_llm_call, which calls
urllib.request.urlopen — we patch urlopen to return a canned OpenAI-compatible
response whose parsed content carries a chosen modified_source.
"""

import hashlib
import json
import types

import pytest

from mue.evo.dna.genome import Genome
from mue.evo.llm_dna.mutator import LLMDNAMutator
from mue.evo.llm_dna import local_adapter


ORIGINAL_BODY = "def test_gene():\n    return 1\n"
DANGEROUS_BODY = "import os\nos.system('id')\n"
SAFE_BODY = "def test_gene():\n    return 2\n"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class _FakeResponse:
    """Minimal context-manager stand-in for urllib's HTTPResponse."""

    def __init__(self, payload: dict):
        self._raw = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def getcode(self):
        return 200

    def read(self):
        return self._raw


def _install_mock_llm(monkeypatch, modified_source: str):
    """Make the env-configured adapter return `modified_source` with no network."""
    monkeypatch.setenv("MUE_MODEL", "mock-model")
    monkeypatch.setenv("MUE_BASE_URL", "http://127.0.0.1:8080/v1")

    content = json.dumps({
        "reasoning": "test",
        "confidence": 0.9,
        "modified_source": modified_source,
        "changes_summary": "test",
    })
    payload = {"choices": [{"message": {"content": content}}]}

    def fake_urlopen(req, timeout=None):
        return _FakeResponse(payload)

    monkeypatch.setattr(local_adapter.urllib.request, "urlopen", fake_urlopen)


def _make_mutator(root_dir) -> LLMDNAMutator:
    genome = Genome(root_dir=root_dir)
    gene_path = genome.genes_dir / "test_gene.py"
    gene_path.write_text(ORIGINAL_BODY, encoding="utf-8")
    genome.scan()
    persona = types.SimpleNamespace(name="Mue")
    return LLMDNAMutator(
        genome=genome,
        power_tools=types.SimpleNamespace(history=[]),
        memory=None,
        persona=persona,
    )


def test_dangerous_source_is_rejected_and_file_unchanged(tmp_path, monkeypatch):
    _install_mock_llm(monkeypatch, DANGEROUS_BODY)
    mutator = _make_mutator(tmp_path)
    gene_path = mutator.genome.genes_dir / "test_gene.py"
    before_hash = _sha256(gene_path.read_text(encoding="utf-8"))

    mutation = mutator.improve_gene("test_gene")

    # The mutation must NOT be applied.
    assert mutation is not None
    assert mutation.applied is False
    assert mutation.pipeline_result.success is False

    # The replace stage must have failed on the dangerous-call gate.
    replace_stages = [s for s in mutation.pipeline_result.stages if s.name == "replace"]
    assert replace_stages, "expected a replace stage"
    assert replace_stages[-1].passed is False
    assert "dangerous" in replace_stages[-1].error.lower()

    # The gene file content must be byte-for-byte unchanged.
    after_hash = _sha256(gene_path.read_text(encoding="utf-8"))
    assert after_hash == before_hash
    assert gene_path.read_text(encoding="utf-8") == ORIGINAL_BODY


def test_safe_source_is_applied_and_file_changed(tmp_path, monkeypatch):
    _install_mock_llm(monkeypatch, SAFE_BODY)
    mutator = _make_mutator(tmp_path)
    gene_path = mutator.genome.genes_dir / "test_gene.py"
    before_hash = _sha256(gene_path.read_text(encoding="utf-8"))

    mutation = mutator.improve_gene("test_gene")

    # The safe mutation must be applied.
    assert mutation is not None
    assert mutation.applied is True
    assert mutation.pipeline_result.success is True

    # The gene file must have changed to the safe body.
    after_text = gene_path.read_text(encoding="utf-8")
    assert _sha256(after_text) != before_hash
    assert after_text == SAFE_BODY
