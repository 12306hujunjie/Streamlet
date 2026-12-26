"""Architecture fitness tests: acyclic layering and pure-stdlib sandbox hygiene."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src" / "streamlet"

# Allowed internal imports per module (enforces strict acyclic DAG).
ALLOWED_INTERNAL_IMPORTS: dict[str, set[str]] = {
    "exceptions": set(),
    "context": set(),
    "ast": {"exceptions"},
    "mermaid": {"ast"},
    "spi": {"exceptions", "context", "ast"},
    "validator": {"exceptions", "ast", "spi"},
    "evaluator": {"exceptions", "ast", "spi", "validator"},
    "checkpointer": {"spi"},
    "validation": {"exceptions", "ast"},
    "codec": {"exceptions", "ast", "spi"},
    "worker": {"exceptions", "context", "ast", "spi", "validation", "codec"},
    "local_backend": {
        "exceptions",
        "context",
        "ast",
        "spi",
        "validation",
        "worker",
    },
    "runtime": {
        "exceptions",
        "ast",
        "spi",
        "validator",
        "evaluator",
        "local_backend",
        "codec",
    },
    "dsl": {"exceptions", "ast", "mermaid", "spi", "validator", "runtime"},
    "__init__": {
        "exceptions",
        "context",
        "ast",
        "mermaid",
        "spi",
        "validator",
        "checkpointer",
        "codec",
        "local_backend",
        "runtime",
        "dsl",
    },
}

L0_L1_MODULES = frozenset(
    {"exceptions", "context", "ast", "mermaid", "spi", "validator", "evaluator"}
)

FORBIDDEN_L0_L1_IMPORTS = frozenset(
    {
        "pydantic",
        "pydantic_core",
        "anyio",
        "tenacity",
        "time",
        "threading",
        "uuid",
        "random",
        "logging",
        "asyncio",
    }
)

FORBIDDEN_IMPORT_TIME_MODULES = frozenset(
    {
        "pydantic",
        "pydantic_core",
        "anyio",
        "tenacity",
        "threading",
        "uuid",
        "random",
        "logging",
        "asyncio",
    }
)


def _extract_imports(py_file: Path) -> tuple[set[str], set[str]]:
    """Return (internal_streamlet_submodules, external_root_modules)."""
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    internal: set[str] = set()
    external: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root == "streamlet":
                    parts = alias.name.split(".")
                    if len(parts) > 1:
                        internal.add(parts[1])
                else:
                    external.add(root)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                if node.module:
                    internal.add(node.module.split(".", 1)[0])
                else:
                    for alias in node.names:
                        internal.add(alias.name)
            elif node.module:
                root = node.module.split(".", 1)[0]
                if root == "streamlet":
                    parts = node.module.split(".")
                    if len(parts) > 1:
                        internal.add(parts[1])
                else:
                    external.add(root)

    return internal, external


def test_strict_acyclic_layering() -> None:
    """Every module in src/streamlet must respect the layered import allowlist."""
    for py_file in sorted(SRC_DIR.glob("*.py")):
        mod_name = py_file.stem
        assert mod_name in ALLOWED_INTERNAL_IMPORTS, (
            f"Unexpected module {mod_name!r}; register it in ALLOWED_INTERNAL_IMPORTS."
        )
        internal, external = _extract_imports(py_file)
        disallowed_internal = internal - ALLOWED_INTERNAL_IMPORTS[mod_name]
        assert not disallowed_internal, (
            f"{mod_name}.py has disallowed internal imports: "
            f"{sorted(disallowed_internal)}"
        )
        if mod_name in L0_L1_MODULES:
            disallowed_ext = external & FORBIDDEN_L0_L1_IMPORTS
            assert not disallowed_ext, (
                f"L0/L1 module {mod_name}.py imports forbidden modules: "
                f"{sorted(disallowed_ext)}"
            )


def test_top_level_import_is_pure_stdlib() -> None:
    """Importing streamlet must not eagerly load third-party or IO modules."""
    import streamlet

    assert isinstance(streamlet.__version__, str)

    code = (
        "import sys, streamlet; "
        f"forbidden = {sorted(FORBIDDEN_IMPORT_TIME_MODULES)!r}; "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'Unexpected eagerly loaded modules: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
