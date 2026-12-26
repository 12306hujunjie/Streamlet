"""Core ``Flow`` wrapper, operator coercion helpers, and combinator functions."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Final, Generic, TypeVar, cast, overload

from streamlet.ast import (
    Bind,
    Catch,
    Expr,
    Loop,
    Map,
    Named,
    NodeExpr,
    NodeSpec,
    OutputRef,
    Par,
    Route,
    Safe,
    Seq,
    Wait,
    flatten_seq,
)
from streamlet.exceptions import WiringError
from streamlet.mermaid import render_mermaid
from streamlet.runtime import current_runtime
from streamlet.spi import Result
from streamlet.validator import CompiledFlow, compile_flow, validate_portable

__all__ = [
    "Flow",
    "loop",
    "named",
    "par",
    "safe",
    "wait",
]

OutT = TypeVar("OutT")
OutT_co = TypeVar("OutT_co", covariant=True)
_NextT = TypeVar("_NextT")
_AltT = TypeVar("_AltT")
_T = TypeVar("_T")

_EXPR_TYPES: Final[tuple[type[Any], ...]] = (
    NodeExpr,
    Bind,
    Seq,
    Par,
    Map,
    Route,
    Catch,
    Safe,
    Loop,
    Wait,
    Named,
)


def _coerce_list(items: list[Any]) -> Expr:
    """Convert ``[a, b]`` into :class:`Par` and ``[step, ...]`` into :class:`Map`."""
    if not items:
        raise WiringError("Parallel or map list expression cannot be empty")
    if len(items) == 2 and items[1] is Ellipsis:
        if items[0] is Ellipsis:
            raise WiringError("Map target cannot be Ellipsis")
        return Map(body=_coerce_expr(items[0]))
    if any(item is Ellipsis for item in items):
        raise WiringError("Map syntax requires exactly [step, ...]")
    return Par(branches=tuple(_coerce_expr(item) for item in items))


def _coerce_route_mapping(mapping: Mapping[Any, Any]) -> Route:
    """Convert ``{key: branch, ...: default}`` into :class:`Route`."""
    branches: list[tuple[Any, Expr]] = []
    default: Expr | None = None
    for key, val in mapping.items():
        if key is Ellipsis:
            default = _coerce_expr(val)
        else:
            branches.append((key, _coerce_expr(val)))
    return Route(branches=tuple(branches), default=default)


def _coerce_expr(obj: Any, *, allow_route: bool = False) -> Expr:
    """Coerce a DSL operand into an immutable AST :data:`Expr`."""
    if isinstance(obj, Flow):
        return obj.expr
    if isinstance(obj, list):
        return _coerce_list(obj)
    if allow_route and isinstance(obj, Mapping):
        return _coerce_route_mapping(obj)
    expected = (
        "Flow, list ([a, b] or [step, ...]), or route dict"
        if allow_route
        else "Flow or list ([a, b] or [step, ...])"
    )
    raise WiringError(f"Expected {expected}, got {type(obj).__name__!r}")


def _coerce_catch(primary: Expr, other: Any) -> Catch:
    """Convert fallback operand or exception-handler mapping into :class:`Catch`."""
    if not isinstance(other, Mapping):
        return Catch(primary=primary, default=_coerce_expr(other))

    handlers: list[tuple[type[BaseException], Expr]] = []
    default: Expr | None = None
    for key, val in other.items():
        if key is Ellipsis:
            default = _coerce_expr(val)
        elif isinstance(key, tuple):
            if not key:
                raise WiringError("Catch exception tuple cannot be empty")
            handler_expr = _coerce_expr(val)
            for exc_type in key:
                handlers.append((exc_type, handler_expr))
        else:
            handlers.append((key, _coerce_expr(val)))
    return Catch(primary=primary, handlers=tuple(handlers), default=default)


def _validate_loop_count(count: Any) -> int:
    if isinstance(count, bool) or not isinstance(count, int):
        raise WiringError(f"Loop repetition count must be an int >= 1, got {count!r}")
    return count


def coerce_spawn_item(item: Any) -> Expr:
    """Normalize a ``@node(spawns=...)`` entry into an immutable :data:`Expr`."""
    if isinstance(item, Flow):
        return item.expr
    if isinstance(item, NodeSpec):
        return NodeExpr(item)
    if isinstance(item, _EXPR_TYPES):
        return cast(Expr, item)
    raise WiringError(
        "spawns entries must be Node, Flow, NodeSpec, or Expr; "
        f"got {type(item).__name__!r}"
    )


class Flow(Generic[OutT_co]):
    """Immutable declarative workflow wrapper around an L1 AST :data:`Expr`."""

    __slots__ = ("_expr",)

    def __init__(self, expr: Expr) -> None:
        self._expr = expr

    @property
    def expr(self) -> Expr:
        """Return the underlying immutable AST expression."""
        return self._expr

    @property
    def out(self) -> OutputRef:
        """Return a lexical :class:`OutputRef` referencing this expression's output."""
        return OutputRef(self._expr)

    @overload
    def __rshift__(self, other: Flow[_NextT]) -> Flow[_NextT]: ...

    @overload
    def __rshift__(self, other: list[Any] | Mapping[Any, Any]) -> Flow[Any]: ...

    def __rshift__(self, other: Any) -> Flow[Any]:
        rhs = _coerce_expr(other, allow_route=True)
        return Flow(flatten_seq(self._expr, rhs))

    def __rrshift__(self, other: list[Any]) -> Flow[OutT_co]:
        lhs = _coerce_expr(other, allow_route=False)
        return Flow(flatten_seq(lhs, self._expr))

    @overload
    def __or__(self, other: Flow[_AltT]) -> Flow[OutT_co | _AltT]: ...

    @overload
    def __or__(self, other: list[Any] | Mapping[Any, Any]) -> Flow[Any]: ...

    def __or__(self, other: Any) -> Flow[Any]:
        return Flow(_coerce_catch(self._expr, other))

    def __ror__(self, other: list[Any]) -> Flow[Any]:
        lhs = _coerce_expr(other, allow_route=False)
        return Flow(Catch(primary=lhs, default=self._expr))

    def __mul__(self, count: int) -> Flow[OutT_co]:
        steps = _validate_loop_count(count)
        return Flow(Loop(body=self._expr, max_steps=steps))

    def __rmul__(self, count: int) -> Flow[OutT_co]:
        steps = _validate_loop_count(count)
        return Flow(Loop(body=self._expr, max_steps=steps))

    def __call__(self, *args: Any, **kwargs: Any) -> Flow[OutT_co]:
        """Declaratively bind positional and keyword arguments onto the entry layer."""
        return Flow(Bind(self._expr, args=args, kwargs=kwargs))

    def to_mermaid(self, *, direction: str = "LR") -> str:
        """Render this workflow as a deterministic Mermaid flowchart.

        Args:
            direction: Mermaid layout direction (``"LR"``, ``"RL"``, ``"TB"``,
                ``"TD"``, or ``"BT"``).

        Returns:
            Mermaid flowchart source string.
        """
        return render_mermaid(self._expr, direction=direction)

    def validate(self, *, portable: bool = False) -> CompiledFlow:
        """Statically compile and validate this workflow.

        Args:
            portable: When ``True``, also runs :func:`validate_portable`.

        Returns:
            The compiled :class:`CompiledFlow` artifact.
        """
        compiled = compile_flow(self._expr)
        if portable:
            validate_portable(compiled)
        return compiled

    def run(self, /, *args: Any, **kwargs: Any) -> OutT_co:
        """Execute this workflow synchronously on the active :class:`Runtime`."""
        return cast(OutT_co, current_runtime().run(self, *args, **kwargs))

    async def arun(self, /, *args: Any, **kwargs: Any) -> OutT_co:
        """Execute this workflow asynchronously on the active :class:`Runtime`."""
        return cast(OutT_co, await current_runtime().arun(self, *args, **kwargs))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Flow):
            return NotImplemented
        return self._expr == other._expr

    def __repr__(self) -> str:
        return f"Flow({self._expr!r})"


@overload
def named(alias: str, target: Flow[OutT]) -> Flow[OutT]: ...


@overload
def named(alias: str, target: list[Any]) -> Flow[Any]: ...


def named(alias: str, target: Flow[Any] | list[Any]) -> Flow[Any]:
    """Attach a lexical ``alias`` to ``target`` for unambiguous ``.out`` references."""
    return Flow(Named(alias=alias, expr=_coerce_expr(target)))


@overload
def safe(target: Flow[OutT]) -> Flow[Result[OutT]]: ...


@overload
def safe(target: list[Any]) -> Flow[Result[Any]]: ...


def safe(target: Flow[Any] | list[Any]) -> Flow[Result[Any]]:
    """Wrap ``target`` so outcomes and exceptions return as :class:`Result`."""
    return Flow(Safe(expr=_coerce_expr(target)))


@overload
def loop(
    body: Flow[OutT],
    *,
    until: Callable[[Any], bool] | None = None,
    max_steps: int,
) -> Flow[OutT]: ...


@overload
def loop(
    body: list[Any],
    *,
    until: Callable[[Any], bool] | None = None,
    max_steps: int,
) -> Flow[Any]: ...


def loop(
    body: Flow[Any] | list[Any],
    *,
    until: Callable[[Any], bool] | None = None,
    max_steps: int,
) -> Flow[Any]:
    """Repeat ``body`` up to ``max_steps`` times, stopping early on ``until``."""
    return Flow(Loop(body=_coerce_expr(body), max_steps=max_steps, until=until))


@overload
def wait(
    key: str,
    *,
    schema: type[_T],
    timeout: float | None = None,
) -> Flow[_T]: ...


@overload
def wait(
    key: str,
    *,
    schema: None = None,
    timeout: float | None = None,
) -> Flow[Any]: ...


@overload
def wait(
    key: str,
    *,
    schema: Any,
    timeout: float | None = None,
) -> Flow[Any]: ...


def wait(
    key: str,
    *,
    schema: Any = None,
    timeout: float | None = None,
) -> Flow[Any]:
    """Declare a human-in-the-loop or external signal wait point."""
    return Flow(Wait(key=key, schema=schema, timeout_s=timeout))


def par(*branches: Flow[Any] | list[Any]) -> Flow[tuple[Any, ...]]:
    """Construct a parallel fan-out :class:`Flow` supporting entry ``()`` binding."""
    if not branches:
        raise WiringError("par() requires at least one branch")
    return Flow(Par(branches=tuple(_coerce_expr(branch) for branch in branches)))
