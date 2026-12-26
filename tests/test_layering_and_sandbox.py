"""Architecture fitness tests: acyclic layering and pure-stdlib sandbox hygiene."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src" / "streamlet"

# Allowed cross-module internal imports per logical module (strict acyclic DAG).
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


def _file_identity(py_file: Path) -> tuple[str, str, tuple[str, ...]]:
    """Return ``(logical_mod, full_module_name, package_parts)`` for ``py_file``."""
    rel = py_file.relative_to(SRC_DIR)
    if len(rel.parts) == 1:
        logical_mod = py_file.stem
        full_name = (
            "streamlet" if py_file.stem == "__init__" else f"streamlet.{py_file.stem}"
        )
        return logical_mod, full_name, ("streamlet",)

    logical_mod = rel.parts[0]
    pkg_parts = ("streamlet", *rel.parts[:-1])
    if py_file.stem == "__init__":
        full_name = ".".join(pkg_parts)
    else:
        full_name = ".".join((*pkg_parts, py_file.stem))
    return logical_mod, full_name, pkg_parts


def _extract_imports(
    py_file: Path,
    known_modules: set[str],
) -> tuple[set[str], set[str]]:
    """Return ``(internal_module_paths, external_root_modules)`` for ``py_file``."""
    _, _, pkg_parts = _file_identity(py_file)
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    internal: set[str] = set()
    external: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root == "streamlet":
                    internal.add(alias.name)
                else:
                    external.add(root)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                up = node.level - 1
                anchor = pkg_parts[: len(pkg_parts) - up] if up else pkg_parts
                if node.module:
                    base = ".".join((*anchor, *node.module.split(".")))
                    internal.add(base)
                    for alias in node.names:
                        candidate = f"{base}.{alias.name}"
                        if candidate in known_modules:
                            internal.add(candidate)
                else:
                    for alias in node.names:
                        internal.add(".".join((*anchor, alias.name)))
            elif node.module:
                root = node.module.split(".", 1)[0]
                if root == "streamlet":
                    if node.module == "streamlet":
                        for alias in node.names:
                            internal.add(f"streamlet.{alias.name}")
                    else:
                        internal.add(node.module)
                        for alias in node.names:
                            candidate = f"{node.module}.{alias.name}"
                            if candidate in known_modules:
                                internal.add(candidate)
                else:
                    external.add(root)

    return internal, external


def _find_cycle(graph: dict[str, set[str]]) -> list[str] | None:
    """Return a directed cycle path if ``graph`` contains any cycle, else ``None``."""
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=visited
    stack: list[str] = []

    def _dfs(node: str) -> list[str] | None:
        state[node] = 1
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            nxt_state = state.get(nxt, 0)
            if nxt_state == 1:
                idx = stack.index(nxt)
                return [*stack[idx:], nxt]
            if nxt_state == 0:
                cycle = _dfs(nxt)
                if cycle is not None:
                    return cycle
        stack.pop()
        state[node] = 2
        return None

    for start in sorted(graph):
        if state.get(start, 0) == 0:
            cycle = _dfs(start)
            if cycle is not None:
                return cycle
    return None


def test_strict_acyclic_layering() -> None:
    """Every file in src/streamlet must obey cross-module & intra-package DAGs."""
    py_files = sorted(SRC_DIR.rglob("*.py"))
    known_modules = {_file_identity(f)[1] for f in py_files}
    intra_graphs: dict[str, dict[str, set[str]]] = {}

    for py_file in py_files:
        logical_mod, full_name, _ = _file_identity(py_file)
        assert logical_mod in ALLOWED_INTERNAL_IMPORTS, (
            f"Unexpected module {logical_mod!r} ({py_file}); "
            "register it in ALLOWED_INTERNAL_IMPORTS."
        )
        internal_paths, external = _extract_imports(py_file, known_modules)

        cross_internal: set[str] = set()
        intra_targets: set[str] = set()
        for target in internal_paths:
            parts = target.split(".")
            if len(parts) < 2:
                continue
            target_logical = parts[1]
            if target_logical != logical_mod:
                cross_internal.add(target_logical)
            elif target != full_name and target in known_modules:
                intra_targets.add(target)

        disallowed_internal = cross_internal - ALLOWED_INTERNAL_IMPORTS[logical_mod]
        assert not disallowed_internal, (
            f"{py_file.relative_to(SRC_DIR)} has disallowed internal imports: "
            f"{sorted(disallowed_internal)}"
        )
        if logical_mod in L0_L1_MODULES:
            disallowed_ext = external & FORBIDDEN_L0_L1_IMPORTS
            assert not disallowed_ext, (
                f"L0/L1 module {py_file.relative_to(SRC_DIR)} imports forbidden "
                f"modules: {sorted(disallowed_ext)}"
            )

        intra_graphs.setdefault(logical_mod, {})[full_name] = intra_targets

    for logical_mod, graph in sorted(intra_graphs.items()):
        cycle = _find_cycle(graph)
        assert cycle is None, (
            f"Cyclic intra-package import detected in {logical_mod!r}: "
            f"{' -> '.join(cycle)}"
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
