"""Layer 6a: Built-in Pydantic v2 runtime input/output validation middleware."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from streamlet import _helpers, _validation
from streamlet._context import NextCall, NodeCall
from streamlet._validation import (
    _clear_validation_cache as _clear_validation_cache,
)
from streamlet._validation import (
    _get_validator as _get_validator,
)


class PydanticValidationMiddleware:
    """Built-in :class:`~streamlet.plugins.Middleware` validating inputs and outputs."""

    def __init__(self, *, validate_outputs: bool = True) -> None:
        self._validate_outputs = _helpers.validate_bool(
            "validate_outputs", validate_outputs
        )

    async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
        """Validate inputs before ``call_next`` and outputs afterward."""
        if call.spec.metadata.get("validate") is False:
            return await call_next(call)
        node_name = call.spec.name
        node_path = call.node_path
        plan = _validation._get_plan(call.spec.fn, node_name=node_name)
        validated_args, validated_kwargs, changed = _validation._validate_inputs(
            plan, call.args, call.kwargs, node_name=node_name, node_path=node_path
        )
        next_call = (
            replace(call, args=validated_args, kwargs=validated_kwargs)
            if changed
            else call
        )
        result = await call_next(next_call)
        if not self._validate_outputs:
            return result
        return _validation._validate_output(
            plan, result, node_name=node_name, node_path=node_path
        )


__all__ = ["PydanticValidationMiddleware"]
