"""Internal Pydantic v2 input/output validation for node callables."""

from __future__ import annotations

import contextlib
import functools
import inspect
import sys
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Final, ForwardRef, cast, get_type_hints

from pydantic import ConfigDict, PydanticUserError, TypeAdapter, ValidationError

from streamlet._helpers import inspect_signature, unwrap_callable
from streamlet.exceptions import InputValidationError, OutputValidationError

_CONFIG: Final = ConfigDict(arbitrary_types_allowed=True)


@dataclass(frozen=True, slots=True)
class _Plan:
    signature: inspect.Signature
    params: Mapping[str, TypeAdapter[Any]]
    returns: TypeAdapter[Any] | None


_PLANS: weakref.WeakKeyDictionary[Any, _Plan] = weakref.WeakKeyDictionary()


def validate_inputs(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    *,
    node_name: str,
    node_path: str,
) -> tuple[tuple[Any, ...], Mapping[str, Any]]:
    """Bind and coerce arguments; raise ``InputValidationError`` on mismatch."""
    plan = _plan(fn, node_name)
    if not plan.params:
        return args, kwargs
    try:
        bound = plan.signature.bind(*args, **kwargs)
    except TypeError as exc:
        raise InputValidationError(
            f"Invalid arguments for node {node_name!r}: {exc}",
            node_name=node_name,
            node_path=node_path,
        ) from exc
    for name, value in list(bound.arguments.items()):
        adapter = plan.params.get(name)
        if adapter is None:
            continue
        kind = plan.signature.parameters[name].kind
        if kind is inspect.Parameter.VAR_POSITIONAL:
            value = tuple(
                _check(
                    adapter,
                    v,
                    node_name=node_name,
                    param_name=name,
                    node_path=node_path,
                )
                for v in value
            )
        elif kind is inspect.Parameter.VAR_KEYWORD:
            value = {
                k: _check(
                    adapter,
                    v,
                    node_name=node_name,
                    param_name=name,
                    node_path=node_path,
                )
                for k, v in value.items()
            }
        else:
            value = _check(
                adapter,
                value,
                node_name=node_name,
                param_name=name,
                node_path=node_path,
            )
        bound.arguments[name] = value
    return bound.args, bound.kwargs


def validate_output(
    fn: Callable[..., Any], value: Any, *, node_name: str, node_path: str
) -> Any:
    """Coerce a return value; raise ``OutputValidationError`` on mismatch."""
    adapter = _plan(fn, node_name).returns
    if adapter is None:
        return value
    try:
        return adapter.validate_python(value)
    except ValidationError as exc:
        raise OutputValidationError(
            f"{node_name} -> return: {exc}", node_name=node_name, node_path=node_path
        ) from exc


def _check(
    adapter: TypeAdapter[Any],
    value: Any,
    *,
    node_name: str,
    param_name: str,
    node_path: str,
) -> Any:
    try:
        return adapter.validate_python(value)
    except ValidationError as exc:
        raise InputValidationError(
            f"{node_name}({param_name}): {exc}",
            node_name=node_name,
            node_path=node_path,
        ) from exc


def _plan(fn: Callable[..., Any], node_name: str) -> _Plan:
    try:
        return _PLANS[fn]
    except (KeyError, TypeError):
        pass
    target, is_class = _annotation_target(fn)
    hints = _hints(target)
    signature = inspect_signature(fn, node_name=node_name)
    params = {
        name: adapter
        for name in signature.parameters
        if name in hints and (adapter := _adapter(hints[name])) is not None
    }
    returns = None if is_class or "return" not in hints else _adapter(hints["return"])
    plan = _Plan(signature, params, returns)
    with contextlib.suppress(TypeError):
        _PLANS[fn] = plan
    return plan


def _annotation_target(fn: Any) -> tuple[Any, bool]:
    target = unwrap_callable(fn)
    while isinstance(target, functools.partial):
        target = unwrap_callable(target.func)
    if isinstance(target, type):
        return cast(Any, target).__init__, True
    if inspect.isroutine(target):
        return target, False
    return type(target).__call__, False


def _hints(target: Any) -> dict[str, Any]:
    """Resolve type hints; unresolvable entries are skipped one by one."""
    type_params = getattr(target, "__type_params__", ())
    localns = {tp.__name__: tp for tp in type_params} if type_params else None
    with contextlib.suppress(Exception):
        return get_type_hints(target, localns=localns, include_extras=True)
    if sys.version_info >= (3, 14):
        import annotationlib

        raw = annotationlib.get_annotations(
            target, format=annotationlib.Format.FORWARDREF
        )
    else:
        raw = dict(getattr(target, "__annotations__", None) or {})
    globalns = getattr(inspect.unwrap(target), "__globals__", None)
    hints: dict[str, Any] = {}
    for key, annotation in raw.items():

        def probe() -> None: ...

        probe.__annotations__ = {key: annotation}
        with contextlib.suppress(Exception):
            hints.update(get_type_hints(probe, globalns, localns, include_extras=True))
    return {k: v for k, v in hints.items() if not isinstance(v, (str, ForwardRef))}


def _adapter(hint: Any) -> TypeAdapter[Any] | None:
    if hint is Any or hint is object:
        return None
    for config in (_CONFIG, None):
        try:
            adapter: TypeAdapter[Any] = TypeAdapter(hint, config=config)
        except PydanticUserError:
            continue
        except Exception:
            return None
        return adapter if adapter.pydantic_complete else None
    return None
