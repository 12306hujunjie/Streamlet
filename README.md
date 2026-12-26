# Streamlet

[![Tests](https://github.com/12306hujunjie/Streamlet/actions/workflows/test.yml/badge.svg)](https://github.com/12306hujunjie/Streamlet/actions/workflows/test.yml) [![codecov](https://codecov.io/gh/12306hujunjie/Streamlet/branch/main/graph/badge.svg)](https://codecov.io/gh/12306hujunjie/Streamlet) [![PyPI](https://img.shields.io/pypi/v/streamlet-py.svg)](https://pypi.org/project/streamlet-py/) [![Python](https://img.shields.io/pypi/pyversions/streamlet-py.svg)](https://pypi.org/project/streamlet-py/) [![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**真正轻量的声明式代数工作流 IR 与 5 协议可插拔微内核**：用普通 Python 函数与 `@node` 声明任务，零反射静态编译为不可变、进程无关的 Flow IR；内置 `anyio` + `pydantic` + `immutables` + `cloudpickle` 四大轻量进程内底座，开箱即享结构化并发、输入/输出校验自愈重试、持久化不可变映射与跨进程闭包序列化。

- **极简顶层入口**：`streamlet` 顶层严格仅导出 **15** 个面向业务开发者的核心符号；全内核收敛为 9 个正交无环实现模块 + `__init__.py`。
- **5 个严格正交 SPI 协议**：
  - **Tier 1（流级）**：`FlowRunner`（整图执行，外部运行器直接用标准 Python 包装 `LocalRunner`）、`FlowCompiler[T]`（整图编译目标，如内置 `MermaidCompiler`）。
  - **Tier 2（节点级）**：`Executor`（按 `tags` 路由本地/进程/GPU/远端）、`Middleware`（单一显式有序洋葱，统一承载重试、校验、超时、OTel Span 与日志）、`ExtensionHandler`（解释开放扩展 `ExtExpr` 原语）。
- **开箱即用的显式默认洋葱**：默认 `default_middlewares()` 顺序为 `[RetryMiddleware(), PydanticValidationMiddleware(), TimeoutMiddleware()]`，`OutputValidationError` 开箱即支持自愈重试，`InputValidationError` 绝不误重试；通过 `Runtime(validate=False)` 或 `Runtime(middlewares=[...])` 可随时关闭或完全接管。
- **跨进程无约束序列化**：基于 `cloudpickle` + `immutables.Map` + 纯 `StepPath` 索引，闭包、`lambda`、`__main__` 与 `@node` 均可直接跨进程传输与执行。

## 安装

```bash
uv add streamlet-py
# 或使用 pip
pip install streamlet-py
```

## 快速开始

```python
from streamlet import node


@node
def double(x: int) -> int:
    return x * 2


@node
def add_ten(x: int) -> int:
    return x + 10


assert (double >> add_ten).run(5) == 20
```

## 声明式语法速览

| 语法 | 作用 |
|---|---|
| `step(k=v)` | 唯一声明式参数绑定入口（执行请用 `.run()` / `await .arun()`） |
| `step.out` / `named("alias", step)` | 零反射词法引用上游产出，同名节点复现时用 `named()` 消歧 |
| `a >> b` / `[a, b]` / `par(a, b)` | 顺序管道与静态并行（自动按元数解包至下游位置参数） |
| `[step, ...]` | 动态序列映射（基于 `anyio` `CapacityLimiter` 受控并发，拒绝 `str`/`bytes`/`Mapping`） |
| `a >> {k: b, ...: d}` | 条件路由（区分 `bool`/`int`，支持 `None` 键与 `...` 默认分支） |
| `primary \| fallback` / `{Exc: fb}` | 异常回退（支持元组异常键与 `Error` 哨兵注入 `ErrorRecord`） |
| `safe(step)` | 故障隔离，返回 `Flow[Result[OutT]]` |
| `step * n` / `loop(step, until=..., max_steps=...)` | 有界循环（`until` 支持同步与异步谓词） |
| `ext(kind, name, ...)` | 开放扩展原语 `ExtExpr`，供外挂插件（如 HITL `wait()`）解释 |

## 示例

### 1. 基础声明式流：`.out`、`named()`、并行、路由与 `to_mermaid()`

```python
from streamlet import named, node


@node
def parse_order(raw: dict[str, object]) -> dict[str, object]:
    return raw


@node
def risk_score(order: dict[str, object]) -> int:
    return 10 if float(str(order["amount"])) < 500 else 80


@node
def is_vip(order: dict[str, object]) -> bool:
    return str(order["id"]).startswith("vip-")


@node
def pick_route(score: int, vip: bool) -> str:
    return "fast" if score < 50 or vip else "manual"


@node
def fast_approve(order: dict[str, object]) -> str:
    return f"{order['id']}:approved"


@node
def manual_review(order: dict[str, object]) -> str:
    return f"{order['id']}:review"


parsed = named("order", parse_order)
workflow = (
    parsed
    >> [risk_score, is_vip]
    >> pick_route
    >> {
        "fast": fast_approve(order=parsed.out),
        ...: manual_review(order=parsed.out),
    }
)
assert "flowchart LR" in workflow.to_mermaid()
assert workflow.run({"id": "vip-1", "amount": 900.0}) == "vip-1:approved"
assert workflow.run({"id": "std-2", "amount": 900.0}) == "std-2:review"
```

### 2. 动态映射、`safe()`、`Catch` + `Error` 哨兵与 `loop()`

```python
from streamlet import Error, ErrorRecord, Result, loop, node, safe


@node
def parse_ids(raw: str) -> list[int]:
    return [int(x) for x in raw.split(",")]


@node
def scale(item: int, factor: int = 2) -> int:
    if item < 0:
        raise ValueError(f"negative: {item}")
    return item * factor


@node
def summarize(results: list[Result[int]]) -> dict[str, list[int]]:
    return {
        "ok": [r.unwrap() for r in results if r.ok],
        "failed_idx": [i for i, r in enumerate(results) if not r.ok],
    }


@node
def unstable(x: int) -> int:
    raise KeyError(f"missing:{x}")


@node
def recover(x: int, err: ErrorRecord) -> str:
    return f"recovered:{x}:{err.matches(KeyError)}"


@node
def step_up(n: int) -> int:
    return n + 1


assert (parse_ids >> [safe(scale(factor=10)), ...] >> summarize).run("3,-1,5") == {
    "ok": [30, 50],
    "failed_idx": [1],
}
assert (unstable | {(ValueError, KeyError): recover(err=Error)}).run(7) == "recovered:7:True"
assert loop(step_up, until=lambda n: n >= 5, max_steps=10).run(1) == 5
```

### 3. 开箱自愈校验、标签路由与 `Middleware` 可观测性

```python
from typing import Any

from pydantic import BaseModel

from streamlet import RetryPolicy, Runtime, current_flow, node
from streamlet.exceptions import OutputValidationError
from streamlet.local import LoggingMiddleware, default_middlewares
from streamlet.spi import NextCall, NodeCall, run_node_callable


class Answer(BaseModel):
    value: int


class GpuExecutor:
    @property
    def tags(self) -> frozenset[str]:
        return frozenset({"gpu", "cuda12"})

    async def execute(self, call: NodeCall) -> Any:
        return await run_node_callable(call)


attempts = 0
observed_attempts: list[int] = []


class AttemptRecorder:
    async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
        observed_attempts.append(call.attempt)
        return await call_next(call)


@node(
    tags="gpu",
    retry=RetryPolicy(max_attempts=3, backoff_s=0.0, retry_on=(OutputValidationError,)),
)
def infer(x: int) -> Answer:
    global attempts
    attempts += 1
    if attempts < 2:
        return {"value": "bad-int"}  # type: ignore[return-value]
    return {"value": x + current_flow().resource("bias")}  # type: ignore[return-value]


rt = Runtime(
    executors=[GpuExecutor()],
    middlewares=default_middlewares(
        outer=[LoggingMiddleware()],
        attempt=[AttemptRecorder()],
    ),
    resources={"bias": 10},
    strict_tags=True,
)
result = rt.run(infer, "5")
assert isinstance(result, Answer) and result.value == 15
assert observed_attempts == [1, 2]
```

## 文档索引

- **[核心架构设计文档（SSOT）](docs/核心架构设计文档.md)**：轻量微内核不变量、模块无环 DAG、5 协议 SPI、显式洋葱中间件与 `StepPath` 规范。
- **[API 参考](docs/API参考.md)**：顶层 15 符号与全部子模块公开 API、签名与可运行示例。
- **[开发指南](CLAUDE.md)**：工程约束、模块分层与 `uv` 质量门禁命令。

## 开发命令（`uv`）

```bash
uv lock --check && uv sync --group dev
uv run --frozen ruff check src/ tests/
uv run --frozen ruff format --check src/ tests/
uv run --frozen mypy src/streamlet/ tests/typecheck/
uv run --frozen bandit -r src/
uv run --frozen pytest --cov=streamlet --cov-branch --cov-report=term-missing
uv build
```

## 许可证

MIT — 详见 [LICENSE](LICENSE)。
