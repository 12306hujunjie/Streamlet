"""Deterministic step-path grammar and bijective percent-encoding helpers."""

from __future__ import annotations

from typing import Final, TypeAlias
from urllib.parse import quote, unquote

__all__ = [
    "PATH_CATCH_DEFAULT",
    "PATH_CATCH_TRY",
    "PATH_FLOW_RESULT",
    "PATH_ROUTE_DECISION",
    "PATH_ROUTE_DEFAULT",
    "PATH_SAFE",
    "PATH_SUBFLOW",
    "StepPath",
    "catch_handler_segment",
    "escape_path_token",
    "format_step_path",
    "loop_segment",
    "map_segment",
    "named_segment",
    "node_segment",
    "par_segment",
    "parse_step_path",
    "route_branch_segment",
    "seq_segment",
    "unescape_path_token",
    "wait_segment",
]

StepPath: TypeAlias = tuple[str, ...]

PATH_ROUTE_DECISION: Final[str] = "$route"
PATH_ROUTE_DEFAULT: Final[str] = "r*"
PATH_CATCH_TRY: Final[str] = "try"
PATH_CATCH_DEFAULT: Final[str] = "fb*"
PATH_SAFE: Final[str] = "safe"
PATH_SUBFLOW: Final[str] = "$sub"
PATH_FLOW_RESULT: Final[str] = "$flow_result"


def escape_path_token(value: str) -> str:
    """Percent-encode a user identifier into a collision-free step-path token.

    Preserves RFC 3986 unreserved ASCII characters (``A-Z``, ``a-z``, ``0-9``,
    ``-``, ``_``, ``.``, ``~``) and UTF-8 percent-encodes all other characters
    (including ``/``, ``%``, ``[``, ``]``, ``@``, ``$``, whitespace, and
    Unicode). Strictly bijective with :func:`unescape_path_token`.
    """
    return quote(value, safe="-_.~", encoding="utf-8")


def unescape_path_token(token: str) -> str:
    """Decode a percent-encoded token produced by :func:`escape_path_token`."""
    return unquote(token, encoding="utf-8", errors="strict")


def _indexed_segment(prefix: str, index: int) -> str:
    if index < 0:
        raise ValueError(f"Step path index must be >= 0, got {index}")
    return f"{prefix}{index}"


def seq_segment(index: int) -> str:
    """Return the step-path segment for ``Seq`` step ``index`` (``s{index}``)."""
    return _indexed_segment("s", index)


def par_segment(index: int) -> str:
    """Return the step-path segment for ``Par`` branch ``index`` (``p{index}``)."""
    return _indexed_segment("p", index)


def map_segment(index: int) -> str:
    """Return the step-path segment for ``Map`` item ``index`` (``m{index}``)."""
    return _indexed_segment("m", index)


def loop_segment(index: int) -> str:
    """Return the step-path segment for ``Loop`` iteration ``index`` (``i{index}``)."""
    return _indexed_segment("i", index)


def route_branch_segment(index: int) -> str:
    """Return the step-path segment for ``Route`` branch ``index`` (``r{index}``)."""
    return _indexed_segment("r", index)


def catch_handler_segment(index: int) -> str:
    """Return the step-path segment for ``Catch`` handler ``index`` (``fb{index}``)."""
    return _indexed_segment("fb", index)


def named_segment(alias: str) -> str:
    """Return the escaped step-path segment for ``Named`` (``n[{alias}]``)."""
    return f"n[{escape_path_token(alias)}]"


def wait_segment(key: str) -> str:
    """Return the escaped step-path segment for ``Wait`` (``wait[{key}]``)."""
    return f"wait[{escape_path_token(key)}]"


def node_segment(name: str) -> str:
    """Return the escaped step-path segment for ``NodeExpr`` (``@{name}``)."""
    return f"@{escape_path_token(name)}"


def format_step_path(segments: StepPath) -> str:
    """Render an internal ``StepPath`` tuple as a canonical ``/``-delimited string.

    Args:
        segments: Tuple of non-empty ``/``-free path segments.

    Returns:
        Canonical rendered path (``"/"`` when ``segments`` is empty).

    Raises:
        ValueError: If any segment is empty or contains ``"/"``.
    """
    if not segments:
        return "/"
    for segment in segments:
        if not segment or "/" in segment:
            raise ValueError(
                f"Step path segment must be non-empty and '/'-free, got {segment!r}"
            )
    return "/" + "/".join(segments)


def parse_step_path(rendered: str) -> StepPath:
    """Parse a canonical ``/``-delimited step path back into its segment tuple.

    Args:
        rendered: Canonical path produced by :func:`format_step_path`.

    Returns:
        Tuple of path segments (empty tuple for ``"/"``).

    Raises:
        ValueError: If ``rendered`` does not start with ``"/"`` or has empty
            segments.
    """
    if rendered == "/":
        return ()
    if not rendered.startswith("/"):
        raise ValueError(f"Step path must start with '/', got {rendered!r}")
    parts = rendered[1:].split("/")
    if any(not part for part in parts):
        raise ValueError(f"Step path contains an empty segment: {rendered!r}")
    return tuple(parts)
