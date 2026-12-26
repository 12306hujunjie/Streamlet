# Streamlet v3.0 API 参考文档

> **文档定位**：本文档为 Streamlet v3.0 公开 API 速查与可执行示例参考，所有架构不变量、分层边界与 SPI 语义以 [核心架构设计文档](核心架构设计文档.md) 为唯一事实源（SSOT）。所有 `python` 代码块均由 `tests/test_docs_examples.py` 在 `python -W error` 隔离进程中自动执行校验。

---

## 1. 顶层导入与纯 stdlib 惰性加载约定

`streamlet` 顶层包采用 **100% PEP 562 `__getattr__` 惰性导出**（共 92 个公开符号，定义于 `streamlet.__all__`）：

- 导入 `streamlet`、声明式 DSL（`@node`/`Node`/`Flow`/`wait`/`safe`/`loop`/`named`/`par`/`Error`）、`Runtime` 及全部 L0/L1 类型时，**仅加载 Python 标准库**，零 `pydantic`/`anyio`/`tenacity`/`threading`/`uuid`/`random`/`logging`/`asyncio` 提前导入；
- 默认 L2 实现（`LocalBackend`、`JsonCodec`、`InMemoryCheckpointer`）仅在显式访问对应属性或走 `Runtime` 默认执行路径时按需加载。

```python
import sys

from streamlet import Error, Flow, Node, Runtime, loop, named, node, par, safe, wait

forbidden = {
    "pydantic",
    "pydantic_core",
    "anyio",
    "tenacity",
    "threading",
    "uuid",
    "random",
    "logging",
    "asyncio",
}
assert not (forbidden & set(sys.modules))
assert all(
    symbol is not None
    for symbol in (Error, Flow, Node, Runtime, loop, named, node, par, safe, wait)
)
```

| 导出分组 | 主要公开符号（详见 `streamlet.__all__`） |
|---|---|
| 版本 | `__version__` |
| 声明式 DSL | `node`、`Node`、`Flow`、`named`、`safe`、`loop`、`wait`、`par`、`Error` |
| 运行时与上下文 | `Runtime`、`current_runtime`、`FlowContext`、`NodeContext`、`current_flow` |
| 校验与可视化 | `CompiledFlow`、`PipeMode`、`ResolvedRef`、`compile_flow`、`check_backend_capabilities`、`validate_portable`、`render_mermaid` |
| AST 与路径 | `NodeSpec`、`RetryPolicy`、`OutputRef`、`Expr`、`ExprDescriptor`、`StepPath`、11 冻结 AST（`NodeExpr`/`Bind`/`Seq`/`Par`/`Map`/`Route`/`Catch`/`Safe`/`Loop`/`Wait`/`Named`）、`topology_digest`、`walk_expr` |
| SPI 契约与 DTO | `ExecutionBackend`、`BackendCapabilities`、`ExecutionHost`、`Checkpointer`、`Codec`、`Middleware`、`NextFn`、`EventSink`、`Plugin`、`RuntimeConfigBuilder`、`WorkerHook`、`WorkerEnv`、`WorkerEnvBuilder`、`FlowStatus`、`NodeStatus`、`UNSET`、`SignalRequest`/`SignalValue`/`SignalPaused`/`SignalResult`、`ErrorRecord`、`Result`、`NodeCall`、`NodeOutcome`、`RunRecord`、`StepRecord`、8 种冻结 `Event` |
| 框架异常与 Token | `PauseToken`、`StreamletError`、`WiringError`、`InputValidationError`、`OutputValidationError`、`NodeTimeoutError`、`WaitTimeoutError`、`FlowTimeoutError`、`RetryExhaustedError`、`ReplayDeterminismError`、`RunAlreadyExistsError`、`AmbiguousSignalError`、`FlowPausedSignal` |
| 内置默认实现（L2） | `LocalBackend`、`JsonCodec`、`InMemoryCheckpointer` |

---

## 2. 声明式 DSL

### 2.1 `@node` 装饰器与 `Node[P, R]`

`@node` 将同步或异步 Python 函数包装为不可变 `Node[P, R]`（`Flow[R]` 子类），提供 4 路 `@overload` + `ParamSpec` 静态类型推导，并拒绝 `functools.partial`（抛出 `WiringError`，请改用声明式 `step(k=v)` 绑定）。

| 参数 | 类型与默认值 | 说明 |
|---|---|---|
| `id` | `str \| None = None` | 全局唯一确定性节点 ID（默认 `f"{fn.__module__}.{fn.__qualname__}"`；跨进程或启用 `Checkpointer` 时 `__main__` 节点须显式指定非 `__main__` ID） |
| `name` | `str \| None = None` | 展示与 `step_path` 节点名（默认 `fn.__name__`） |
| `retry` | `RetryPolicy \| None = None` | 重试与退避策略 |
| `timeout` | `float \| None = None` | **单次尝试**超时秒数（`> 0`） |
| `validate` | `bool \| None = None` | 覆盖 `Runtime.validate` 的 Pydantic 入出参校验开关 |
| `void` | `bool = False` | 为 `True` 时先校验返回注解（若声明）再清空下游管道输出，静态返回类型为 `Node[P, None]` |
| `tags` | `Iterable[str] = ()` | 不可变标签集合（`frozenset[str]`） |
| `meta` | `Mapping[str, Any] \| None = None` | 只读元数据字典（`MappingProxyType`） |
| `spawns` | `Sequence[Flow \| NodeSpec \| Expr] = ()` | 声明该节点允许动态生成的子流白名单 |

`Node[P, R]` 暴露只读属性：`.spec`（`NodeSpec`）、`.fn`、`.id`、`.name`，并继承 `Flow[R]` 的全部运算符与方法。

### 2.2 `Flow[OutT]` 运算符、方法与组合函数

| 语法 / 函数 | 对应 AST | 语义说明 |
|---|---|---|
| `a >> b` | `Seq` | 顺序管道（结合律自动扁平化）；上游输出喂入下游剩余未绑定位置参数，下游剩余位置参数为 `0` 时合法丢弃 |
| `[a, b]` / `par(a, b)` | `Par` | 并行扇出，汇总为 `tuple`；下游可按元数解包或以单参数接收元组；`par(a, b)(x=1)` 支持入口参数绑定 |
| `[step, ...]` | `Map` | 对上游可迭代对象逐项并发执行，返回 `list` |
| `step >> {k: b, ...: d}` | `Route` | 消费上游路由键并清空管道后进入匹配分支（`...` 为默认分支） |
| `a \| fb` / `a \| {Exc: fb(err=Error), ...: d}` | `Catch` | 兜底分支继承 `a` 的上游输入，键支持单异常或 `(ExcA, ExcB)` 元组，通过 `Error` 哨兵注入 `ErrorRecord` |
| `step * n` / `n * step` | `Loop` | 固定重复执行 `n` 次（`n >= 1`，拒绝 `bool`） |
| `loop(body, *, until=None, max_steps=N)` | `Loop` | 最多执行 `N` 次；每次若满足 `until(val)` 提前返回，否则返回第 `N` 次产出 |
| `flow(*args, **kwargs)` | `Bind` | 声明式入口层参数绑定（非执行），支持 `OutputRef` 与 `Catch` 内的 `Error` |
| `flow.out` | `OutputRef` | 词法引用上游产出（仅 `Node`、`Bind`、`Named` 支持） |
| `named(alias, target)` | `Named` | 为复合子流或重复出现的节点提供无歧义词法别名 |
| `safe(target)` | `Safe` | 将正常返回或 `Exception` 统一封装为 `Result[T]` |
| `wait(key, *, schema=None, timeout=None)` | `Wait` | 声明人工审批或外部信号挂起点，返回经 `schema` 校验的信号值 |
| `flow.to_mermaid(*, direction="LR")` | — | 渲染确定性 Mermaid 流程图（支持 `LR`/`RL`/`TB`/`TD`/`BT`） |
| `flow.validate(*, portable=False)` | `CompiledFlow` | 静态编译与接线校验；`portable=True` 追加执行 `validate_portable()` |
| `flow.run(*args, **kwargs)` / `await flow.arun(...)` | — | 在当前激活 `Runtime` 上同步/异步直跑（位置限定 `self, /`，零业务参数名劫持） |

```python
import functools

from streamlet import (
    Error,
    ErrorRecord,
    WiringError,
    named,
    node,
    par,
)

audit_log: list[str] = []


@node
def parse_order(raw: dict[str, int]) -> int:
    return raw["amount"]


@node
def risk_score(amount: int, factor: int) -> int:
    return amount * factor


@node
def is_large(amount: int, factor: int) -> bool:
    return amount * factor >= 100


@node
def choose_channel(score: int, large: bool) -> str:
    return "vip" if large else f"std-{score}"


@node
def vip_approve(amount: int) -> str:
    if amount > 500:
        raise ValueError("limit exceeded")
    return f"vip-ok:{amount}"


@node
def handle_limit(err: ErrorRecord) -> str:
    assert err.matches(ValueError)
    return f"fallback:{err.message}"


@node(void=True)
def record_audit(result: str) -> str:
    audit_log.append(result)
    return result


@node
def summarize(tag: str) -> str:
    return f"done:{tag}"


# 组合：Seq + par 入口绑定 + .out 词法引用 + Route + Catch(Error) + named + void
decision = named(
    "decision",
    parse_order
    >> par(risk_score, is_large)(factor=2)
    >> choose_channel
    >> {
        "vip": vip_approve(amount=parse_order.out)
        | {ValueError: handle_limit(err=Error)},
        ...: summarize(tag="standard"),
    },
)
workflow = decision >> record_audit >> summarize(tag=decision.out)

compiled = workflow.validate()
assert len(compiled.retained_expr_ids) == 2
assert workflow.run({"amount": 60}) == "done:vip-ok:60"
assert workflow.run({"amount": 600}) == "done:fallback:limit exceeded"
assert audit_log == ["vip-ok:60", "fallback:limit exceeded"]
assert workflow.to_mermaid().startswith("flowchart LR")

# @node 显式拒绝 functools.partial
try:
    node(functools.partial(risk_score.fn, factor=2))
except WiringError:
    pass
else:
    raise AssertionError("Expected WiringError for functools.partial")
```

### 2.3 循环、容错 `safe()` 与动态子流（`spawns`）

- `safe(target)` 捕获目标中的 `Exception` 并返回 `Result[T]`（`ok=True/False`、`value`、`error: ErrorRecord | None`、`.unwrap()`）；
- 节点返回 `Flow` 或 `Expr` 时即触发动态子流求值（默认最大递归深度 `64`，超限抛 `RecursionError`；在 `Checkpointer` 或 `cross_process=True` 下须在 `@node(spawns=...)` 声明允许派生的节点白名单）。

```python
from streamlet import Flow, Result, loop, node, safe


@node
def increment(x: int) -> int:
    return x + 1


@node
def risky_divide(x: int) -> float:
    return 10.0 / x


@node(id="demo.leaf_double")
def leaf_double(val: int) -> int:
    return val * 2


@node(id="demo.dynamic_router", spawns=(leaf_double,))
def dynamic_router(n: int) -> Flow[int]:
    return leaf_double(val=n + 1)


assert (increment * 3).run(1) == 4
assert loop(increment, until=lambda v: v >= 5, max_steps=10).run(2) == 5
assert loop(increment, until=lambda v: v >= 99, max_steps=3).run(0) == 3

ok_res: Result[float] = safe(risky_divide).run(2)
err_res: Result[float] = safe(risky_divide).run(0)
assert ok_res.ok and ok_res.unwrap() == 5.0
assert not err_res.ok and err_res.error is not None
assert err_res.error.matches(ZeroDivisionError)

assert dynamic_router.run(4) == 10
```

---

## 3. 运行时 `Runtime` 与只读上下文 `current_flow()`

### 3.1 不可变 `Runtime`

`Runtime` 仅有 **8 个正交构造参数**，初始化期执行一次 `Plugin.configure(builder)` 后全部配置冻结（禁止属性修改，修改配置请用 `rt.with_(...)` 派生，且不重复执行未变更插件）：

```text
Runtime(
    backend: ExecutionBackend | None = None,
    checkpointer: Checkpointer | None = None,
    middlewares: Sequence[Middleware] = (),
    sinks: Sequence[EventSink] = (),
    plugins: Sequence[Plugin] = (),
    resources: Mapping[str, Any] | None = None,
    concurrency: int | None = None,
    validate: bool = True,
)
```

| 方法 / 特性 | 签名与契约 |
|---|---|
| 派生配置 | `rt.with_(*, backend=UNSET, checkpointer=UNSET, middlewares=UNSET, sinks=UNSET, plugins=UNSET, resources=UNSET, concurrency=UNSET, validate=UNSET) -> Runtime`（传 `None` 显式清空可选字段） |
| 作用域切换 | `with rt:` 绑定当前上下文运行时，嵌套安全退出恢复；`current_runtime()` 返回当前激活或默认 `Runtime` |
| 业务直跑 | `rt.run(flow, /, *args, **kwargs)` / `await rt.arun(flow, /, *args, **kwargs)` — 位置限定 `flow`，绝不劫持 `run_id`/`flow`/`metadata`/`timeout` 等业务参数名 |
| 选项执行 | `rt.execute(flow, args=(), kwargs=None, *, run_id=None, flow_name=None, flow_version=None, metadata=None, flow_timeout=None)` 及 `await rt.aexecute(...)` |
| 审批恢复 | `rt.resume(flow, run_id, *, signals=None, allow_downstream_changes=False)` 及 `await rt.aresume(...)` |
| 运行取消 | `rt.cancel(run_id) -> bool` / `await rt.acancel(run_id) -> bool`（取消活跃/暂停运行返回 `True`，终态或不存在幂等返回 `False`） |
| 并发重入防线 | 禁止在 `@node` 内对同一有界 `Runtime(concurrency=N)` 嵌套调用 `run`/`arun`/`resume`（立即抛 `WiringError`，应返回动态 `Flow`） |
| `flow_timeout` | 整条流总截止秒数；自动将单步有效超时夹紧至 `min(node.timeout, flow_remaining)`，超时取消并抛 `FlowTimeoutError` |

### 3.2 `current_flow()`（`FlowContext` / `NodeContext`）

在正在执行的同步或异步 `@node` 内调用 `current_flow()`（外部调用抛 `LookupError`）获取只读 `FlowContext`：

- `ctx.run_id: str`、`ctx.name: str`、`ctx.metadata: Mapping[str, Any]`（只读 `MappingProxyType`）；
- `ctx.resource(key: str) -> Any`（缺失抛 `KeyError`）；
- `ctx.node.path: str`、`ctx.node.attempt: int`、`ctx.node.remaining_timeout() -> float | None`、`ctx.node.is_cancelled() -> bool`。

```python
import asyncio

from streamlet import FlowTimeoutError, Runtime, WiringError, current_flow, node


@node(timeout=5.0)
def inspect_ctx(run_id: str, flow: str, timeout: int) -> dict[str, object]:
    ctx = current_flow()
    rem = ctx.node.remaining_timeout()
    return {
        "biz_kwargs": (run_id, flow, timeout),
        "runtime_run_id": ctx.run_id,
        "flow_name": ctx.name,
        "env": ctx.metadata.get("env"),
        "prefix": ctx.resource("prefix"),
        "step_path": ctx.node.path,
        "attempt": ctx.node.attempt,
        "has_timeout": rem is not None and rem > 0,
        "cancelled": ctx.node.is_cancelled(),
    }


rt = Runtime(resources={"prefix": "v3"}, concurrency=2)
derived = rt.with_(resources={"prefix": "v3-derived"})
assert rt.resources["prefix"] == "v3"
assert derived.resources["prefix"] == "v3-derived"

# 零业务参数名劫持：run_id / flow / timeout 原样透传给节点函数
with derived:
    out = inspect_ctx.run(run_id="biz-1", flow="orders", timeout=99)
assert out["biz_kwargs"] == ("biz-1", "orders", 99)
assert out["prefix"] == "v3-derived"

res = derived.execute(
    inspect_ctx,
    kwargs={"run_id": "biz-2", "flow": "orders", "timeout": 10},
    run_id="exec-42",
    flow_name="order_flow",
    metadata={"env": "prod"},
    flow_timeout=2.0,
)
assert res["runtime_run_id"] == "exec-42"
assert res["flow_name"] == "order_flow"
assert res["env"] == "prod"
assert res["step_path"] == "/@inspect_ctx"
assert res["attempt"] == 1
assert res["has_timeout"] is True
assert res["cancelled"] is False


# flow_timeout 超时取消并抛 FlowTimeoutError
@node
async def slow_step() -> str:
    await asyncio.sleep(1.0)
    return "late"


try:
    rt.execute(slow_step, flow_timeout=0.05)
except FlowTimeoutError:
    pass
else:
    raise AssertionError("Expected FlowTimeoutError")


# 有界 Runtime 禁止在节点内重入调用同一实例
@node
def child_step(x: int) -> int:
    return x + 1


@node
def reentrant_step() -> int:
    return rt.run(child_step, 1)


try:
    rt.run(reentrant_step)
except WiringError:
    pass
else:
    raise AssertionError("Expected WiringError on bounded runtime re-entry")
```

---

## 4. 断点续跑与人工审批（HITL）

启用 `Checkpointer` 时，`Evaluator` 独占读写 `RunRecord` 与 `StepRecord`，并按 `JsonCodec` 白名单将输入、步骤产出与最终结果 `$flow_result` 编码为纯 JSON-safe 信封：

- `wait(key, schema=..., timeout=...)` 在信号未提供时非破坏性暂停（`Par`/`Map` 中健康兄弟分支继续完成并落盘），顶层统一抛出 `FlowPausedSignal(run_id, tokens)`；
- `rt.resume(flow, run_id, signals=...)` 支持按精确 `token.step_path` 或唯一逻辑 `key` 预匹配信号（同 `key` 命中 `>= 2` 挂起点立即抛 `AmbiguousSignalError`）；
- 已 `COMPLETED` 的运行再次 `resume` 幂等返回已保存的 `$flow_result`；
- 下游拓扑变更后可通过 `allow_downstream_changes=True` 仅验真已执行前缀安全续跑。

```python
from pydantic import BaseModel

from streamlet import (
    FlowPausedSignal,
    InMemoryCheckpointer,
    Runtime,
    node,
    wait,
)


class Approval(BaseModel):
    approved: bool
    reviewer: str


@node(id="hitl.prepare")
def prepare(order_id: str) -> str:
    return f"order:{order_id}"


@node(id="hitl.finalize")
def finalize(decision: Approval, order: str) -> str:
    verdict = "approved" if decision.approved else "rejected"
    return f"{order}:{verdict}:{decision.reviewer}"


@node(id="hitl.finalize_v2")
def finalize_v2(decision: Approval, order: str) -> str:
    return f"v2:{order}:{decision.reviewer}"


flow_v1 = (
    prepare
    >> wait("approve", schema=Approval, timeout=60.0)
    >> finalize(order=prepare.out)
)
flow_v2 = (
    prepare
    >> wait("approve", schema=Approval, timeout=60.0)
    >> finalize_v2(order=prepare.out)
)

cp = InMemoryCheckpointer()
rt = Runtime(checkpointer=cp)

try:
    rt.execute(flow_v1, args=("ord-42",), run_id="run-42", flow_version="1.0")
except FlowPausedSignal as paused:
    assert paused.run_id == "run-42"
    assert len(paused.tokens) == 1
    assert paused.tokens[0].key == "approve"
else:
    raise AssertionError("Expected FlowPausedSignal")

# 下游节点升级后使用 allow_downstream_changes=True 恢复
result = rt.resume(
    flow_v2,
    "run-42",
    signals={"approve": {"approved": True, "reviewer": "alice"}},
    allow_downstream_changes=True,
)
assert result == "v2:order:ord-42:alice"

# 已完成 run_id 再次 resume 幂等返回 $flow_result；cancel 幂等返回 False
assert rt.resume(flow_v2, "run-42") == "v2:order:ord-42:alice"
assert rt.cancel("run-42") is False

# 对暂停中的 run_id 调用 cancel 返回 True
try:
    rt.execute(flow_v1, args=("ord-43",), run_id="run-43")
except FlowPausedSignal:
    pass
assert rt.cancel("run-43") is True
assert rt.cancel("run-43") is False
```

---

## 5. 重试策略、核心数据结构与异常体系

### 5.1 `RetryPolicy` 与重试边界

```text
RetryPolicy(
    max_attempts: int = 3,
    backoff_s: float = 0.1,
    backoff_factor: float = 2.0,
    max_backoff_s: float = 30.0,
    max_duration: float | None = None,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
    jitter: float = 0.0,
)
```

- `@node(timeout=T)` 控制**单次尝试**超时；`RetryPolicy(max_duration=...)` 控制包含退避在内的重试总时限，若下一次退避将超出剩余预算则提前中止，绝不睡进 `NodeTimeoutError`；
- `InputValidationError` 与同步节点返回协程/awaitable（`SyncAwaitableError`）**硬性不可重试**；
- `OutputValidationError` 默认 `retryable=False`，仅当显式写入 `retry_on=(OutputValidationError, ...)` 时允许自愈重试。

### 5.2 12 个框架异常与 `ErrorRecord` / `Result[T]` / `PauseToken`

所有 12 个框架异常均继承 `StreamletError(Exception)`，默认 `retryable=False`，共享统一 `__reduce__` 实现跨进程无损 pickle：

| 异常类 | 基类与关键属性 | 典型触发场景 |
|---|---|---|
| `StreamletError` | `Exception`，`retryable: bool = False` | 框架统一基类 |
| `WiringError` | `StreamletError` | 静态拓扑接线、`.out` 歧义/越界、能力不足、可移植性失败、有界并发重入 |
| `InputValidationError` | `StreamletError` | 节点入参或信号 Pydantic 校验失败（硬性不可重试） |
| `OutputValidationError` | `StreamletError` | 节点返回值 Pydantic 校验失败（默认不可重试，支持显式 `retry_on` opt-in） |
| `NodeTimeoutError` | `StreamletError, TimeoutError` | 单次节点尝试超出 `timeout` |
| `WaitTimeoutError` | `StreamletError, TimeoutError` | `wait` 超过 `deadline_ns`（可被 `Catch` 捕获） |
| `FlowTimeoutError` | `StreamletError, TimeoutError` | 整条流超出 `flow_timeout` |
| `RetryExhaustedError` | `StreamletError` | 重试次数或 `max_duration` 耗尽（`__cause__` 保留末次异常） |
| `ReplayDeterminismError` | `StreamletError` | 恢复时拓扑摘要或已执行前缀分歧 |
| `RunAlreadyExistsError` | `StreamletError` | 对已存在的 `run_id` 重复 `execute` |
| `AmbiguousSignalError` | `StreamletError` | 逻辑信号 `key` 匹配到 `>= 2` 个挂起点 |
| `FlowPausedSignal` | `StreamletError`，`run_id`、`tokens: tuple[PauseToken, ...]` | 顶层非破坏性暂停信号（绝不穿过内部执行栈） |

```python
import pickle

from streamlet import (
    ErrorRecord,
    FlowPausedSignal,
    InputValidationError,
    NodeTimeoutError,
    OutputValidationError,
    PauseToken,
    RetryExhaustedError,
    RetryPolicy,
    node,
)

# OutputValidationError 仅在显式列入 retry_on 时重试
attempts = 0


@node(
    retry=RetryPolicy(
        max_attempts=3,
        backoff_s=0.0,
        retry_on=(OutputValidationError,),
    )
)
def self_healing_output() -> int:
    global attempts
    attempts += 1
    return "not-an-int" if attempts == 1 else 42  # type: ignore[return-value]


assert self_healing_output.run() == 42
assert attempts == 2


# InputValidationError 在入参校验阶段即被拦截且硬性不可重试（不进入函数体）
input_calls = 0


@node(retry=RetryPolicy(max_attempts=3, backoff_s=0.0, retry_on=(Exception,)))
def strict_int(x: int) -> int:
    global input_calls
    input_calls += 1
    return x


try:
    strict_int.run("bad")
except InputValidationError as exc:
    assert exc.retryable is False
    assert input_calls == 0
else:
    raise AssertionError("Expected InputValidationError")


# ErrorRecord 跨边界匹配与框架异常无损 pickle
token = PauseToken(step_path="/s0/wait[ok]", key="ok", created_at_ns=100)
sig = FlowPausedSignal("r-1", (token,))
restored = pickle.loads(pickle.dumps(sig))
assert restored.run_id == "r-1" and restored.tokens == (token,)

rec = ErrorRecord.from_exception(NodeTimeoutError("step timed out"))
assert rec.matches(NodeTimeoutError, TimeoutError)
assert not rec.matches(RetryExhaustedError)
```

---

## 6. 5 条正交 SPI、白名单 `JsonCodec` 与默认实现

外部后端、持久化、可观测与缓存扩展仅需依赖 `streamlet.spi`（零内核改动、零私有导入）：

| SPI / 组件 | 核心方法与契约 |
|---|---|
| `ExecutionBackend` | `capabilities: BackendCapabilities`（`supports_retry`/`supports_timeout`/`event_sourced`/`blocking_wait`/`cross_process`）、`run_node(call, host) -> NodeOutcome`、`run_parallel(branches, *, concurrency)`、`resolve(value)`、`wait_signal(req) -> SignalValue \| SignalPaused`、`shield(fn)`、`now_ns()`、`new_run_id()`、`is_replaying()` |
| `Checkpointer` | 5 个异步方法：`save_run`、`load_run`、`update_run_status`、`save_step`、`load_steps`（仅持久化纯 JSON-safe 信封） |
| `Codec` / `JsonCodec` | `bind_scope(schemas, nodes)`、`encode`/`decode`、`encode_expr`/`decode_expr`；严格零 `importlib`，支持 `BaseModel`/白名单 `dataclass`/`Enum`/`datetime`/`UUID`/`Decimal`/`Path`/`Result`/`ErrorRecord`/`PauseToken`/非 `str` 字典键及保留键 `$streamlet` 双射转义 |
| `Middleware` | `replay_safe: bool` + `async __call__(call: NodeCall, call_next: NextFn) -> NodeOutcome`；在 `event_sourced=True` 后端下拒绝 `replay_safe=False` 中间件 |
| `EventSink` | `__call__(event: Event) -> Awaitable[None] \| None`；接收 8 种冻结事件（`FlowStarted`/`FlowPaused`/`FlowResumed`/`FlowFinished`/`NodeQueued`/`NodeStarted`/`NodeRetrying`/`NodeFinished`）；无 Sink 或重放态零事件分配，Sink 异常经 `RuntimeWarning` 隔离 |
| `Plugin` | `configure(builder: RuntimeConfigBuilder)`（`add_middleware`/`add_sink`/`add_resource`/`add_worker_hook`/`set_codec`），`Runtime.__init__` 仅执行一次 |
| `WorkerEnv` & `run_step_fn` | `streamlet.worker.run_step_fn` / `run_step_fn_sync`（严格零 `anyio`）供本机 `LocalBackend` 与远端 Worker 进程共享，统一挂载 `current_flow()`、`WorkerEnv.hooks` 与 Pydantic 校验 |
| `LocalBackend` | 内置 `anyio` 默认后端，支持 `default_concurrency`/`leaf_concurrency`/`clock_ns`/`id_factory` 与每 Run 隔离的 `.scoped(...)` |

```python
import json
from collections.abc import Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from typing import Any

from streamlet import (
    Event,
    FlowContext,
    FlowFinished,
    FlowStarted,
    InMemoryCheckpointer,
    JsonCodec,
    NextFn,
    NodeCall,
    NodeFinished,
    NodeOutcome,
    NodeSpec,
    Runtime,
    RuntimeConfigBuilder,
    WiringError,
    current_flow,
    node,
)


@dataclass(frozen=True)
class MetricTag:
    team: str
    code: int


class TraceHeaderMiddleware:
    replay_safe = True

    async def __call__(self, call: NodeCall, call_next: NextFn) -> NodeOutcome:
        headers = {**call.headers, "x-trace": f"trace:{call.run_id}"}
        return await call_next(replace(call, headers=headers))


class TelemetryPlugin:
    def __init__(self) -> None:
        self.events: list[Event] = []
        self.hook_traces: list[str] = []

    def _worker_hook(
        self,
        spec: NodeSpec,
        ctx: FlowContext,
        headers: Mapping[str, str],
    ) -> AbstractContextManager[None]:
        self.hook_traces.append(f"{spec.name}:{headers.get('x-trace', '')}")
        return nullcontext()

    def configure(self, builder: RuntimeConfigBuilder) -> None:
        builder.add_middleware(TraceHeaderMiddleware())
        builder.add_sink(self.events.append)
        builder.add_resource("env", "staging")
        builder.add_worker_hook(self._worker_hook)
        builder.set_codec(JsonCodec(schemas=(MetricTag,)))


@node(id="spi_demo.produce")
def produce(code: int) -> dict[int, object]:
    env = current_flow().resource("env")
    return {
        1: MetricTag(team=env, code=code),
        2: {"$streamlet": "literal-user-value"},
    }


plugin = TelemetryPlugin()
cp = InMemoryCheckpointer()
rt = Runtime(checkpointer=cp, plugins=(plugin,))

out = rt.execute(produce, args=(200,), run_id="spi-run-1")
assert out == {
    1: MetricTag(team="staging", code=200),
    2: {"$streamlet": "literal-user-value"},
}
assert plugin.hook_traces == ["produce:trace:spi-run-1"]
assert any(isinstance(ev, FlowStarted) for ev in plugin.events)
assert any(isinstance(ev, NodeFinished) for ev in plugin.events)
assert any(isinstance(ev, FlowFinished) for ev in plugin.events)

# 验证 JsonCodec 白名单安全边界与纯 JSON 往返
codec = JsonCodec(schemas=(MetricTag,))
raw_json = json.dumps(codec.encode(out))
assert codec.decode(json.loads(raw_json)) == out

untrusted = JsonCodec()
try:
    untrusted.decode(json.loads(raw_json))
except WiringError:
    pass
else:
    raise AssertionError("Expected WiringError for unwhitelisted dataclass")
```

---

## 相关文档

- [核心架构设计文档（SSOT）](核心架构设计文档.md)
- [项目快速开始（README）](../README.md)
- [MIT 许可证](../LICENSE)
