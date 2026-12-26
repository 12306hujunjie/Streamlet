"""Executable verification of all Python code blocks and links in v3 docs."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote

import pytest
from markdown_it import MarkdownIt
from markdown_it.token import Token

REPO_ROOT = Path(__file__).resolve().parents[1]
DOC_FILES: tuple[Path, ...] = (
    REPO_ROOT / "README.md",
    REPO_ROOT / "docs" / "API参考.md",
)


@dataclass(frozen=True, slots=True)
class _CodeBlock:
    """Single extracted fenced Python code block from a Markdown document."""

    doc_rel: str
    index: int
    start_line: int
    code: str


def _parse_markdown(text: str) -> list[Token]:
    """Parse Markdown text with GFM table support enabled."""
    return MarkdownIt("commonmark").enable("table").parse(text)


def _extract_python_blocks(doc_path: Path) -> list[_CodeBlock]:
    """Extract all fenced ``python`` code blocks from ``doc_path``."""
    if not doc_path.is_file():
        return []
    rel = doc_path.relative_to(REPO_ROOT).as_posix()
    tokens = _parse_markdown(doc_path.read_text(encoding="utf-8"))
    blocks: list[_CodeBlock] = []
    for token in tokens:
        if token.type != "fence":
            continue
        info_parts = token.info.strip().split()
        lang = info_parts[0].lower() if info_parts else ""
        if lang != "python":
            continue
        start_line = (token.map[0] + 1) if token.map else 1
        blocks.append(
            _CodeBlock(
                doc_rel=rel,
                index=len(blocks) + 1,
                start_line=start_line,
                code=token.content,
            )
        )
    return blocks


def _iter_link_hrefs(tokens: list[Token]) -> list[str]:
    """Return every ``href`` from ``link_open`` tokens (including nested inline)."""
    hrefs: list[str] = []
    stack: list[Token] = list(reversed(tokens))
    while stack:
        token = stack.pop()
        if token.type == "link_open":
            href = token.attrGet("href")
            if isinstance(href, str):
                hrefs.append(href)
        if token.children:
            stack.extend(reversed(token.children))
    return hrefs


def _collect_all_blocks() -> list[_CodeBlock]:
    blocks: list[_CodeBlock] = []
    for doc_path in DOC_FILES:
        blocks.extend(_extract_python_blocks(doc_path))
    return blocks


_ALL_BLOCKS: list[_CodeBlock] = _collect_all_blocks()


@pytest.mark.parametrize(
    "doc_path",
    DOC_FILES,
    ids=lambda p: p.relative_to(REPO_ROOT).as_posix(),
)
def test_doc_exists_and_has_runnable_python_blocks(doc_path: Path) -> None:
    assert doc_path.is_file(), f"Missing documentation file: {doc_path}"
    blocks = _extract_python_blocks(doc_path)
    assert blocks, f"Expected at least one ```python block in {doc_path}"


@pytest.mark.parametrize(
    "block",
    _ALL_BLOCKS,
    ids=lambda b: f"{b.doc_rel}#block{b.index}@L{b.start_line}",
)
def test_doc_python_example_runs_cleanly(block: _CodeBlock) -> None:
    proc = subprocess.run(
        [sys.executable, "-W", "error", "-c", block.code],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, (
        f"Doc example failed: {block.doc_rel} block #{block.index} "
        f"(line {block.start_line})\n"
        f"--- STDOUT ---\n{proc.stdout}\n"
        f"--- STDERR ---\n{proc.stderr}"
    )


@pytest.mark.parametrize(
    "doc_path",
    DOC_FILES,
    ids=lambda p: p.relative_to(REPO_ROOT).as_posix(),
)
def test_doc_internal_relative_links_resolve(doc_path: Path) -> None:
    assert doc_path.is_file(), f"Missing documentation file: {doc_path}"
    tokens = _parse_markdown(doc_path.read_text(encoding="utf-8"))
    broken: list[str] = []
    for href in _iter_link_hrefs(tokens):
        if not href or href.startswith(("#", "http://", "https://", "mailto:")):
            continue
        target_part = unquote(href.split("#", 1)[0])
        if not target_part:
            continue
        resolved = (doc_path.parent / target_part).resolve()
        if not resolved.exists():
            broken.append(f"{href!r} -> {resolved}")
    assert not broken, f"Broken relative links in {doc_path}: {broken}"
