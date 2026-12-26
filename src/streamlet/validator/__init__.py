"""Static workflow compiler, wiring validator, and portability checker.

This L1 microkernel package depends exclusively on the Python standard library
and L0/L1 modules (:mod:`streamlet.exceptions`, :mod:`streamlet.ast`,
:mod:`streamlet.spi`). It performs zero-reflection static wiring analysis
solely from AST structure and :func:`streamlet.ast.inspect_signature` arity
without ever calling ``typing.get_type_hints()`` or capturing stack frames.
"""

from __future__ import annotations

from streamlet.validator._checks import (
    check_backend_capabilities,
    validate_executed_prefix,
    validate_portable,
)
from streamlet.validator._compiler import compile_flow
from streamlet.validator._models import (
    PATH_LOOP_WILDCARD,
    PATH_MAP_WILDCARD,
    CompiledFlow,
    PipeMode,
    ResolvedRef,
    to_static_path,
)

for _public_cls in (CompiledFlow, PipeMode, ResolvedRef):
    _public_cls.__module__ = __name__

__all__ = [
    "PATH_LOOP_WILDCARD",
    "PATH_MAP_WILDCARD",
    "CompiledFlow",
    "PipeMode",
    "ResolvedRef",
    "check_backend_capabilities",
    "compile_flow",
    "to_static_path",
    "validate_executed_prefix",
    "validate_portable",
]
