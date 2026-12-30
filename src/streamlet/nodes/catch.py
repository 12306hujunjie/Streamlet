"""Layer 4b: Catch exception-handling fallback node."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from typing import Any, TypeVar

from streamlet import _helpers, _node_path, _session
from streamlet._node_path import NodePath
from streamlet._results import ErrorRecord
from streamlet._session import EvalContext, RunSession, SavedOutputs
from streamlet.exceptions import FlowDefinitionError, RetryExhaustedError
from streamlet.nodes.base import Flow, _contains_uncatchable_error, _format_grouped
from streamlet.spec import EMPTY_MAPPING

OutT_co = TypeVar("OutT_co", covariant=True)


@dataclass(frozen=True, slots=True, repr=False)
class Catch(Flow[OutT_co]):
    """Exception-handling node with grouped typed handlers and optional default."""

    primary: Flow[Any]
    handlers: tuple[tuple[tuple[type[Exception], ...], Flow[Any]], ...] = ()
    default: Flow[Any] | None = None

    def __post_init__(self) -> None:
        if not self.handlers and self.default is None:
            raise FlowDefinitionError(
                "error fallback handler (primary | fallback) requires at least one "
                "handler or a default"
            )
        normalized: list[tuple[tuple[type[Exception], ...], Flow[Any]]] = []
        for exc_spec, handler in self.handlers:
            exc_types: Any = exc_spec if isinstance(exc_spec, tuple) else (exc_spec,)
            _node_path.validate_exception_types(
                exc_types,
                field_name="error fallback handler (primary | fallback)",
                error_cls=FlowDefinitionError,
            )
            for exc_type in exc_types:
                if issubclass(exc_type, _helpers.UNCATCHABLE_ERRORS):
                    raise FlowDefinitionError(
                        "error fallback handler (primary | fallback) cannot handle "
                        f"uncatchable error {exc_type.__name__}"
                    )
            normalized.append((exc_types, handler))
        object.__setattr__(self, "handlers", tuple(normalized))

    def _output_label(self) -> str:
        return "error fallback handler (primary | fallback)"

    def _needs_grouping(self) -> bool:
        return True

    def children_with_segments(self) -> Iterator[tuple[NodePath, Flow[Any]]]:
        """Yield primary under ``try``, handlers under ``fb{i}``, default ``fb*``."""
        yield ((_node_path.PATH_CATCH_TRY,), self.primary)
        for index, (_, handler) in enumerate(self.handlers):
            yield ((_node_path.catch_handler_segment(index),), handler)
        if self.default is not None:
            yield ((_node_path.PATH_CATCH_DEFAULT,), self.default)

    def hash_tokens(self, output_paths: Mapping[int, list[str]]) -> list[Any]:
        """Return deterministic hash tokens including qualified exception names."""
        del output_paths
        handlers = [
            [_helpers.qualified_name(exc_type) for exc_type in exc_types]
            for exc_types, _ in self.handlers
        ]
        return ["Catch", len(self.handlers), handlers, self.default is not None]

    def format_expr(self) -> str:
        """Format this fallback expression."""
        lhs = _format_grouped(self.primary)
        if not self.handlers and self.default is not None:
            return f"{lhs} | {_format_grouped(self.default)}"
        parts = [
            f"{_format_exc_types(exc_types)}: {handler.format_expr()}"
            for exc_types, handler in self.handlers
        ]
        if self.default is not None:
            parts.append(f"...: {self.default.format_expr()}")
        return f"{lhs} | {{{', '.join(parts)}}}"

    async def _eval(
        self, session: RunSession, ctx: EvalContext, saved: SavedOutputs
    ) -> Any:
        try:
            return await self.primary._eval(
                session,
                ctx.enter(_node_path.PATH_CATCH_TRY),
                _session.clone_outputs(saved),
            )
        except Exception as exc:
            if _contains_uncatchable_error(exc):
                raise
            error_record = session.capture_error(exc)
            matched = self._match_handler(error_record)
            if matched is None:
                raise
            session.release_error(exc)
            segment, fallback_node = matched
            fallback_ctx = replace(
                ctx,
                node_path=(*ctx.node_path, segment),
                active_error=error_record,
                bound_args=(),
                bound_kwargs=EMPTY_MAPPING,
                bind_depth=0,
            )
            return await fallback_node._eval(
                session, fallback_ctx, _session.clone_outputs(saved)
            )

    def _match_handler(self, record: ErrorRecord) -> tuple[str, Flow[Any]] | None:
        for index, (exc_types, handler) in enumerate(self.handlers):
            if _record_matches_handler(record, exc_types):
                return _node_path.catch_handler_segment(index), handler
        if self.default is not None:
            return _node_path.PATH_CATCH_DEFAULT, self.default
        return None


# --- Private Catch Formatting & Matching Helpers ---


def _format_exc_types(exc_types: tuple[type[Exception], ...]) -> str:
    if len(exc_types) == 1:
        return exc_types[0].__name__
    return f"({', '.join(exc_type.__name__ for exc_type in exc_types)})"


def _record_matches_handler(
    record: ErrorRecord, exc_types: tuple[type[Exception], ...]
) -> bool:
    if record.matches(*exc_types):
        return True
    if (
        record.matches(RetryExhaustedError)
        and record.cause is not None
        and record.cause.matches(*exc_types)
    ):
        return True
    return bool(record.sub_errors) and all(
        _record_matches_handler(sub, exc_types) for sub in record.sub_errors
    )


__all__ = ["Catch"]
