"""Pure-stdlib asynchronous workflow evaluator for Streamlet v3.

This L1 microkernel package evaluates statically validated :class:`CompiledFlow`
AST expressions using an immutable :class:`EvalCursor`, table-driven dispatch
across all 11 AST node types, isolated concurrent branch output maps with
static ``retained_expr_ids`` garbage collection, non-destructive pause
propagation, and exclusive :class:`~streamlet.spi.Checkpointer` ownership.
"""

from __future__ import annotations

from streamlet.evaluator._runner import Evaluator
from streamlet.evaluator._state import MAX_SUBFLOW_DEPTH, EvalCursor

__all__ = [
    "MAX_SUBFLOW_DEPTH",
    "EvalCursor",
    "Evaluator",
]
