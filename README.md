# Streamlet

[![Tests](https://github.com/12306hujunjie/Streamlet/actions/workflows/test.yml/badge.svg)](https://github.com/12306hujunjie/Streamlet/actions/workflows/test.yml) [![codecov](https://codecov.io/gh/12306hujunjie/Streamlet/branch/main/graph/badge.svg)](https://codecov.io/gh/12306hujunjie/Streamlet) [![PyPI](https://img.shields.io/pypi/v/streamlet-py.svg)](https://pypi.org/project/streamlet-py/) [![Python](https://img.shields.io/pypi/pyversions/streamlet-py.svg)](https://pypi.org/project/streamlet-py/) [![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Streamlet v3** 是一个面向 Python 3.10–3.14 的**声明式代数 DAG 工作流微内核**（v2 历史版本保留于 git tag `v2.0.0b1`）。

## 核心特性

- **零方法链声明式 DSL**：用普通 Python 函数与组合运算符表达工作流——顺序（`>>`）、并行（`[a, b]`）、动态映射（`[step, ...]`）、条件路由（`>> {k: b, ...: d}`）、异常兜底（`|` 与 `Error`）、故障隔离（`safe()`）、有界循环（`step * n` / `loop()`）、人工暂停（`wait()`）、词法别名（`named()`）、跨级引用（`.out`）与动态子流。
- **微内核极薄、导入期纯 stdlib**：核心依赖仅 `pydantic>=2.11.7,<3` 与 `anyio>=4.0`（零 `tenacity`）；微内核（`exceptions`/`context`/`ast`/`mermaid`/`spi`/`validator`/`evaluator`）与表层 `dsl`/`runtime` 通过 PEP 562 全量惰性导出，导入期零三方库与非纯 I/O 模块，天然兼容事件溯源确定性沙箱。
- **静态装配与确定性路径**：零 `get_type_hints()` 与栈帧反射，仅凭 AST 与函数签名元数做静态接线检查；每个步骤派生全局唯一双射转义 `step_path`，统一驱动 `.out`、断点续跑、人工审批与 Mermaid 导出。
- **5 条正交 SPI 与白名单安全边界**：通过 `ExecutionBackend`、`Checkpointer`、`Middleware`、`EventSink`、`Plugin` 与白名单 `Codec`（零动态 `importlib`）平滑扩展至进程池、Ray、Dask、Celery/Taskiq、Prefect 3、Temporal、SQLite/PostgreSQL 与 OpenTelemetry。

## 安装

需要 Python 3.10–3.14：

```bash
uv add streamlet-py
# 或使用 pip
pip install streamlet-py
```

## 快速开始

### 1. 顺序、并行、`.out`、路由、异常兜底与 Mermaid

使用普通 Python 函数和声明式运算符组合工作流，并直接导出 Mermaid 流程图：

```python
from streamlet import Error, ErrorRecord, node


@node
def parse_order(raw: dict[str, int | str]) -> dict[str, int | str]:
    amount = int(raw["amount"])
    if amount <= 0:
        raise ValueError("amount must be positive")
    return {"id": str(raw["id"]), "amount": amount}


@node
def risk_score(order: dict[str, int | str]) -> int:
    return 10 if int(order["amount"]) < 1000 else 80


@node
def is_vip(order: dict[str, int | str]) -> bool:
    return str(order["id"]).startswith("vip-")


@node
def pick_route(score: int, vip: bool) -> str:
    return "fast" if vip or score < 50 else "review"


@node
def fast_approve(order: dict[str, int | str]) -> str:
    return f"approved:{order['id']}"


@node
def manual_queue(order: dict[str, int | str]) -> str:
    return f"queued:{order['id']}"


@node
def handle_bad_order(raw: dict[str, int | str], err: ErrorRecord) -> str:
    return f"rejected:{raw['id']}:{err.message}"


workflow = (
    (
        parse_order
        >> [risk_score, is_vip]
        >> pick_route
        >> {
            "fast": fast_approve(order=parse_order.out),
            ...: manual_queue(order=parse_order.out),
        }
    )
    | {ValueError: handle_bad_order(err=Error)}
)

assert workflow.run({"id": "vip-1", "amount": 2500}) == "approved:vip-1"
assert workflow.run({"id": "ord-2", "amount": 2500}) == "queued:ord-2"
assert (
    workflow.run({"id": "ord-3", "amount": -5})
    == "rejected:ord-3:amount must be positive"
)
assert workflow.to_mermaid().startswith("flowchart LR")
```

### 2. 断点续跑与人工审批（HITL）

配合 `wait(..., schema=...)` 与 `InMemoryCheckpointer`，审批暂停是非破坏性的，恢复时跳过已完成步骤并对已完成的 Run 幂等返回结果（跨检查点或跨进程场景请为 `__main__` 节点声明显式 `id=`）：

```python
from pydantic import BaseModel

from streamlet import FlowPausedSignal, InMemoryCheckpointer, Runtime, node, wait


class Approval(BaseModel):
    approved: bool
    reviewer: str


executed: list[str] = []


@node(id="demo.prepare")
def prepare(order_id: str) -> str:
    executed.append("prepare")
    return f"order:{order_id}"


@node(id="demo.finalize")
def finalize(decision: Approval, prepared: str) -> str:
    executed.append("finalize")
    verdict = "ok" if decision.approved else "denied"
    return f"{prepared}:{verdict}:{decision.reviewer}"


approval_flow = prepare >> wait("approve", schema=Approval) >> finalize(prepared=prepare.out)
rt = Runtime(checkpointer=InMemoryCheckpointer())

try:
    rt.execute(approval_flow, args=("42",), run_id="run-42")
    raise AssertionError("expected workflow to pause")
except FlowPausedSignal as paused:
    assert paused.run_id == "run-42"
    assert len(paused.tokens) == 1
    assert paused.tokens[0].key == "approve"

result = rt.resume(
    approval_flow,
    "run-42",
    signals={"approve": {"approved": True, "reviewer": "alice"}},
)
assert result == "order:42:ok:alice"
assert executed == ["prepare", "finalize"]

# 对已 COMPLETED 的 run_id 再次 resume 幂等返回保存的结果
assert rt.resume(approval_flow, "run-42") == "order:42:ok:alice"
assert executed == ["prepare", "finalize"]
```

### 3. 重试、故障隔离、`current_flow()` 与插件观测

通过 `RetryPolicy` 控制退避重试，用 `safe()` 将故障捕获为 `Result[T]`，并经不可变 `Plugin` 注入 `EventSink` 与共享资源：

```python
from streamlet import (
    Event,
    FlowFinished,
    RetryPolicy,
    Runtime,
    RuntimeConfigBuilder,
    current_flow,
    node,
    safe,
)

attempts = 0


@node(retry=RetryPolicy(max_attempts=3, backoff_s=0.0, retry_on=(ConnectionError,)))
def fetch_quote(symbol: str) -> str:
    global attempts
    attempts += 1
    if attempts < 2:
        raise ConnectionError("transient network error")
    ctx = current_flow()
    env = ctx.resource("env")
    return f"{env}:{symbol}:attempt={ctx.node.attempt}"


@node
def flaky_parse(text: str) -> int:
    return int(text)


class AuditPlugin:
    def __init__(self) -> None:
        self.events: list[Event] = []

    def configure(self, builder: RuntimeConfigBuilder) -> None:
        builder.add_resource("env", "prod")
        builder.add_sink(self.events.append)


plugin = AuditPlugin()
rt = Runtime(plugins=[plugin], concurrency=4)

assert rt.run(fetch_quote, "AAPL") == "prod:AAPL:attempt=2"
assert any(isinstance(e, FlowFinished) for e in plugin.events)

bad = rt.run(safe(flaky_parse), "not-a-number")
assert not bad.ok
assert bad.error is not None and bad.error.matches(ValueError)
```

## 5 条正交扩展 SPI

| SPI | 职责 | v3.0 默认实现 |
|---|---|---|
| `ExecutionBackend` | 节点执行、重试退避、并发调度、信号等待与取消屏蔽 | `LocalBackend`（`anyio`） |
| `Checkpointer` | 仅持久化纯 JSON-safe `RunRecord` / `StepRecord` 信封 | `InMemoryCheckpointer` |
| `Middleware` | 编排侧洋葱拦截（限流、缓存、追踪头注入，含 `replay_safe`） | —（按需挂载） |
| `EventSink` | 接收 8 种冻结生命周期事件（无 Sink 或重放期零分配） | —（按需挂载） |
| `Plugin` | 构造期一次性冻结注册中间件、Sink、资源、Worker Hook 与 `Codec` | `JsonCodec`（白名单编解码） |

## 文档索引

- **[核心架构设计文档（SSOT）](docs/核心架构设计文档.md)**：系统核心不变量、多视角架构图、5 条 SPI 契约与权衡分析、主流生态兼容性矩阵及故障处理语义。
- **[API 参考文档](docs/API参考.md)**：全量公开导出、声明式 DSL、不可变 `Runtime`、`current_flow()`、核心 DTO/异常与 5 条 SPI 的完整参考与可执行示例。

## 许可证

MIT — 详见 [LICENSE](LICENSE)。
