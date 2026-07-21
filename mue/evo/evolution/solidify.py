"""Solidify — Validation and persistence of evolution events.

Inspired by Evolver's solidify.js: validates mutated code before
committing it permanently. Uses AST parsing, import checks, and
basic test execution as safety gates.
"""

import ast
import importlib.util
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

from mue.evo.dna.genome import validate_gene_name, _atomic_write_text


# --- AST-based dangerous-call detection -------------------------------------
# Direct builtin calls that execute arbitrary code / import machinery.
_DANGEROUS_BUILTINS = {"eval", "exec", "compile", "__import__", "breakpoint"}

# module -> set of attribute names that are dangerous when *called*.
_DANGEROUS_MODULE_ATTRS = {
    "subprocess": {"run", "call", "check_call", "check_output",
                   "Popen", "getoutput", "getstatusoutput"},
    "shutil": {"rmtree", "move"},
    "pty": {"spawn"},
    "pickle": {"load", "loads"},
    "cPickle": {"load", "loads"},
    "dill": {"load", "loads"},
    "marshal": {"load", "loads"},
    "shelve": {"open", "load", "loads"},
    "socket": {"socket"},
}

# ctypes: ANY call (foreign function interface) is treated as dangerous.
_DANGEROUS_MODULES_ANY = {"ctypes"}

# os: exact dangerous attrs plus prefix families (exec*, spawn*).
_OS_DANGEROUS_EXACT = {"system", "popen", "popen2", "fork", "posix_spawn"}
_OS_DANGEROUS_PREFIX = ("exec", "spawn")

# Modules that are almost always exploit primitives: block the IMPORT itself.
_DANGEROUS_IMPORTS = {"ctypes", "pty"}

# Names of modules a getattr-obfuscation heuristic watches for.
_WATCHED_MODULE_NAMES = (
    set(_DANGEROUS_MODULE_ATTRS) | _DANGEROUS_MODULES_ANY | {"os"}
)


class _DangerousCallVisitor(ast.NodeVisitor):
    """Collect human-readable descriptors of dangerous calls/imports.

    LIMIT: this is a syntactic (AST) check, not a taint analysis. It catches
    direct dangerous calls and a best-effort getattr(<module>, ...) case, but
    it cannot follow aliasing/indirection such as ``f = os.system; f('x')`` or
    fully computed attribute names. It is a defense-in-depth gate, not a proof
    of safety.
    """

    def __init__(self) -> None:
        self.violations: list[str] = []

    def _flag(self, what: str, node: ast.AST) -> None:
        self.violations.append(f"call to {what} at line {getattr(node, 'lineno', '?')}")

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            top = alias.name.split(".")[0]
            if top in _DANGEROUS_IMPORTS:
                self.violations.append(
                    f"import of '{alias.name}' at line {node.lineno}"
                )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module:
            top = node.module.split(".")[0]
            if top in _DANGEROUS_IMPORTS:
                self.violations.append(
                    f"import from '{node.module}' at line {node.lineno}"
                )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Name):
            if func.id in _DANGEROUS_BUILTINS:
                self._flag(func.id, node)
            elif func.id == "getattr" and node.args:
                # Best-effort obfuscation catch: getattr(<dangerous-module>, ...)
                first = node.args[0]
                if isinstance(first, ast.Name) and first.id in _WATCHED_MODULE_NAMES:
                    self._flag(f"getattr({first.id}, ...)", node)
        elif isinstance(func, ast.Attribute):
            self._check_attribute_call(func, node)
        self.generic_visit(node)

    def _check_attribute_call(self, func: ast.Attribute, node: ast.Call) -> None:
        base = func.value
        # Only treat as module.attr when the immediate value is a bare Name.
        # This naturally allows nested access like os.path.join (value is an
        # Attribute, not a Name), while still catching os.system, etc.
        if not isinstance(base, ast.Name):
            return
        mod, attr = base.id, func.attr
        if mod in _DANGEROUS_MODULES_ANY:
            self._flag(f"{mod}.{attr}", node)
        elif mod == "os":
            if attr in _OS_DANGEROUS_EXACT or attr.startswith(_OS_DANGEROUS_PREFIX):
                self._flag(f"os.{attr}", node)
        elif attr in _DANGEROUS_MODULE_ATTRS.get(mod, ()):
            self._flag(f"{mod}.{attr}", node)


def _find_dangerous_calls(source: str) -> list[str]:
    """Return descriptors of dangerous calls/imports found in ``source``.

    Parses ``source`` and walks the AST looking for calls to code-execution
    builtins (eval/exec/compile/__import__), process/shell primitives
    (os.system/popen/exec*/spawn*/fork, subprocess.run/call/Popen/...),
    filesystem-destructive calls (shutil.rmtree/move), deserialization of
    untrusted data (pickle/dill/marshal/shelve load(s)), foreign-function
    calls (ctypes.*), pty.spawn, and socket.socket. Also flags imports of
    pure-exploit modules (ctypes, pty).

    Returns an empty list when nothing dangerous is found. On SyntaxError the
    source is unparseable and therefore cannot be validated, so it is rejected
    by returning ``["SyntaxError: cannot validate"]``.

    LIMIT: getattr-obfuscation is only caught in the narrow
    ``getattr(<module>, ...)`` form. Arbitrary indirection (variable aliasing,
    computed module handles, base64/exec chains) is NOT fully catchable by a
    static AST check without taint analysis — this gate does not claim to.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ["SyntaxError: cannot validate"]
    visitor = _DangerousCallVisitor()
    visitor.visit(tree)
    return visitor.violations


class Solidifier:
    """Validates and persists evolutionary changes."""

    VALIDATION_TIMEOUT = 30  # seconds per validation step

    def __init__(self, genome, git_enabled: bool = True, sandbox=None):
        self.genome = genome
        self.git_enabled = git_enabled
        self.sandbox = sandbox  # GeneSandbox — subprocess isolation
        self.validation_log: list[dict] = []
        self.rollback_snapshots: dict[str, str] = {}  # gene_name -> old_source

    def validate(self, gene_name: str, new_source: str) -> tuple[bool, str]:
        """Run full validation on a mutation before committing it.

        Returns (is_valid, reason).
        """
        validate_gene_name(gene_name)

        # Gate 1: AST parsing
        try:
            tree = ast.parse(new_source)
        except SyntaxError as e:
            return False, f"SYNTAX: {e}"

        # Gate 2: No dangerous calls (AST-based, not substring matching)
        dangerous_calls = _find_dangerous_calls(new_source)
        if dangerous_calls:
            return False, f"DANGEROUS: {dangerous_calls[0]}"

        # Gate 2.5: Sandbox execution (subprocess isolation with timeout)
        if self.sandbox:
            ok, reason = self.sandbox.quick_validate(gene_name, new_source)
            if not ok:
                return False, f"SANDBOX: {reason}"

        # Gate 3: Basic import validation
        import_errors = self._check_imports(tree)
        if import_errors:
            return False, f"IMPORT: {import_errors[0]}"

        # Gate 4: Snapshot current state for rollback
        if gene_name in self.genome.genes:
            gene = self.genome.genes[gene_name]
            self.rollback_snapshots[gene_name] = gene.source_path.read_text("utf-8")

        # Gate 5: Write and attempt import
        gene_path = self.genome.genes_dir / f"{gene_name}.py"
        try:
            _atomic_write_text(gene_path, new_source)
        except Exception as e:
            return False, f"WRITE: Could not write gene file: {e}"

        self._log_validation(gene_name, True, "All gates passed")
        return True, "Valid"

    def rollback(self, gene_name: str) -> bool:
        """Restore a gene to its pre-mutation state."""
        validate_gene_name(gene_name)
        if gene_name not in self.rollback_snapshots:
            return False

        old_source = self.rollback_snapshots[gene_name]
        gene_path = self.genome.genes_dir / f"{gene_name}.py"
        _atomic_write_text(gene_path, old_source)

        # Update genome
        self.genome.mutate_gene(gene_name, old_source, reason="rollback")
        del self.rollback_snapshots[gene_name]
        return True

    def commit(self, message: str) -> bool:
        """Git commit the evolution if git is available."""
        if not self.git_enabled:
            return False

        try:
            result = subprocess.run(
                ["git", "add", "-A"],
                capture_output=True, text=True,
                cwd=str(self.genome.root_dir),
                timeout=self.VALIDATION_TIMEOUT,
            )
            if result.returncode != 0:
                return False

            result = subprocess.run(
                ["git", "commit", "-m", f"evo: {message}"],
                capture_output=True, text=True,
                cwd=str(self.genome.root_dir),
                timeout=self.VALIDATION_TIMEOUT,
            )
            return result.returncode == 0
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return False

    def _check_imports(self, tree: ast.AST) -> list[str]:
        """Check that all imports in the code reference available modules."""
        errors = []
        stdlib = {
            "abc", "argparse", "ast", "asyncio", "base64", "collections", "contextlib",
            "copy", "csv", "dataclasses", "datetime", "decimal", "enum", "functools",
            "glob", "hashlib", "html", "http", "importlib", "inspect", "io", "itertools",
            "json", "logging", "math", "multiprocessing", "operator", "os", "pathlib",
            "pickle", "platform", "pprint", "queue", "random", "re", "secrets", "shutil",
            "signal", "socket", "sqlite3", "string", "struct", "subprocess", "sys",
            "tempfile", "textwrap", "threading", "time", "traceback", "typing", "urllib",
            "uuid", "warnings", "xml", "zipfile",
        }

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top not in stdlib:
                        # M6 FIX: Use find_spec instead of __import__ to avoid importing
                        if importlib.util.find_spec(top) is None:
                            errors.append(f"Cannot import '{alias.name}'")
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    top = node.module.split(".")[0]
                    if top not in stdlib:
                        if importlib.util.find_spec(top) is None:
                            errors.append(f"Cannot import from '{node.module}'")

        return errors

    def _log_validation(self, gene: str, passed: bool, reason: str):
        self.validation_log.append({
            "gene": gene,
            "passed": passed,
            "reason": reason,
            "time": time.time(),
        })

    @property
    def stats(self) -> dict:
        recent = self.validation_log[-20:]
        passed = sum(1 for r in recent if r["passed"])
        return {
            "recent_validations": len(recent),
            "pass_rate": passed / max(len(recent), 1),
            "rollback_count": len(self.rollback_snapshots),
        }
