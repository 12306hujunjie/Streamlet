# Streamlet API 参考手册

本手册面向日常使用 Streamlet 编写业务的开发者，按**功能维度**完整列出全部顶层接口、常用参数、超时语义、异常行为与可直接运行的示例。

> 需要编写事件接收器（SSE / 日志）、中间件、自定义存储、远程执行器或 `MockExecutor` 单测配方？请移步 **[插件开发指南](插件开发指南.md)**。
> 想了解内部 20 文件微内核分层、固定叶子流水线、PEP 562 惰性门面与导入规则？请查阅 **[核心架构设计文档](核心架构设计文档.md)**。

---

## 快速导航

| 我想做什么 | 查看章节 |
|---|---|
| 把普通函数/异步函数/类/`partial` 变成节点，配置重试、超时、校验开关、兜底与派生选项 | [1. 节点定义：`@node`、`Node` 与节点级 `fallback`](#1-节点定义nodenode-与节点级-fallback) |
| 顺序串联、并行执行、列表批量并发、透传条件路由、有界循环、动态子流 | [2.1 顺序串联](#21-顺序串联-) · [2.2 并行分支](#22-并行分支-parallela-b) · [2.3 批量并发](#23-批量并发-each) · [2.4 条件路由](#24-条件路由-route) · [2.5 有界循环](#25-有界循环-loop) · [2.6 动态子流](#26-动态子流runtimearun_with-state) |
| 运行入口边界、扁平 `FlowContext`、`ctx.state` 与 `RunTracker` | [3. 运行、配置、状态、事件与上下文](#3-运行配置状态事件与上下文) |
| 细调重试与总预算、超时语义表、Pydantic 校验与断点续跑 | [4. 重试、超时语义、校验与断点续跑](#4-重试超时语义校验与断点续跑) |
| 查某个异常什么时候触发、能不能被 `fallback` 捕获或重试 | [5. 异常速查表](#5-异常速查表) |
| 查全部 10 个子模块的精确导出清单（共 45 个去重符号） | [6. 子模块导出速查表](#6-子模块导出速查表) |

日常高频使用的 **17 个公开符号**全部可直接从顶层 `streamlet` 导入：

```python
from streamlet import (
    ErrorRecord,
    Flow,
    FlowDefinitionError,
    InputValidationError,
    Node,
    OutputValidationError,
    RetryPolicy,
    RoutingError,
    RunState,
    Runtime,
    StreamletError,
    current_context,
    each,
    loop,
    node,
    parallel,
    route,
)

assert (
    len(
        {
            node,
            Node,
            Flow,
            Runtime,
            RetryPolicy,
            ErrorRecord,
            parallel,
            each,
            route,
            loop,
            current_context,
            RunState,
            StreamletError,
            FlowDefinitionError,
            InputValidationError,
            OutputValidationError,
            RoutingError,
        }
    )
    == 17
)
```

---

## 1. 节点定义：`@node`、`Node` 与节点级 `fallback`

用 `@node` 装饰普通同步函数、`async def` 异步函数、`lambda`、闭包、`functools.partial`、类构造器或实现了 `__call__`（同步或异步）的可调用对象，即可得到不可变的叶子 `Node`：

```python compile-only
def node(
    fn: Callable[P, R] | None = None,
    /,
    *,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
    validate: bool = True,
    metadata: Mapping[str, Any] | None = None,
    fallback: Callable[[], FbT] | Callable[[ErrorRecord], FbT] | None = None,
) -> Node[P, R | FbT]: ...
```

### 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `name` | `str \| None` | 函数名 / 类名 | 节点显示名，用于日志、执行路径（`node_path`）与 `Flow.format_expr()`。`functools.partial` 默认取 `partial.func.__name__`。 |
| `tags` | `str \| Iterable[str] \| None` | `None` | 能力标签（如 `"gpu"`、`{"gpu", "cuda12"}`），用于把节点路由给匹配的自定义执行器。 |
| `retry` | `int \| RetryPolicy \| None` | `None` | 重试策略。传整数 `n` 等价于 `RetryPolicy(max_attempts=n)`；传 `RetryPolicy` 可细调退避、抖动、总预算与条件过滤。 |
| `timeout` | `float \| None` | `None` | 单次尝试的超时秒数（正有限浮点数）；超时抛出 `NodeTimeoutError`（`.timeout` 字段一致）。 |
| `validate` | `bool` | `True` | 是否启用该节点的 Pydantic 入参/出参校验；设为 `False` 可逐节点关闭校验。 |
| `metadata` | `Mapping[str, Any] \| None` | `None` | 附着在节点上的只读映射（嵌套 `Mapping` 递归冻结为 `immutables.Map`，保留用户 `list`/`set`/`bytearray` 原类型）。 |
| `fallback` | `Callable \| None` | `None` | 节点级兜底函数，支持 **0 参**（`def default() -> T`）或 **1 位置参**（`def recover(err: ErrorRecord) -> T`），同步、`async def` 与 `functools.partial` 均可；不可调用、生成器或需要 `>= 2` 必填位置参数时在定义期抛 `FlowDefinitionError`。 |

### `Node` 常用属性与派生方法

- **只读属性**：`fn_node.fn`（原始函数，单测时可直接调用）、`fn_node.name`、`fn_node.spec`（统一通过 `fn_node.spec.{tags, retry, timeout, validate, metadata, fallback, ref}` 读取节点配置）。
- **`fn_node.with_options(*, name=..., tags=..., retry=..., timeout=..., validate=..., metadata=...) -> Node[P, R]`**：按需派生新的不可变 `Node`（未传参数保持原样，显式传 `None` 清空对应可选字段，完整保留 `fallback` 与 `ParamSpec` 类型）。
- **`fn_node.with_fallback(fallback) -> Node[P, R | FbT]`**：返回更新了 `spec.fallback` 的新不可变 `Node`（传 `None` 清除兜底），保留完整 `mypy --strict` 联合返回类型推断。
- **不支持直接装饰或作为 `fallback` 的对象**：已有的 `Flow` / `Node`、非可调用对象、无法获取签名的 C 内建函数（如 `int`/`range`/`getattr`）、生成器函数与异步生成器函数。

### `ErrorRecord`（传给 1 参 `fallback`、`ctx.last_error` 与 `FlowEvent.error`）

| 成员 | 类型 / 签名 | 说明 |
|---|---|---|
| `.type_name` | `str` | 异常完整类名（如 `"builtins.ValueError"`、`"streamlet.exceptions.OutputValidationError"`）。 |
| `.message` | `str` | 异常说明文字（自动防护损坏的 `__str__`）。 |
| `.node_name` | `str \| None` | 报错节点名。 |
| `.node_path` | `str \| None` | 报错节点路径（如 `"/s1/@fetch"`、`"/e2/@parse"`）。 |
| `.attempts` | `int` | 实际累计尝试次数（如重试 3 次耗尽时为 `3`，第 2 次遇非重试异常退出时为 `2`）。 |
| `.exception` | `BaseException \| None` | 进程内保留的原始异常对象（判断类型直接用 `isinstance(err.exception, X)`；经 `to_dict()` 或 `TypeAdapter(ErrorRecord).dump_python(mode="json")` 时自动排除）。 |
| `.to_dict()` | `() -> dict[str, Any]` | 返回 JSON 兼容字典（与 `TypeAdapter(ErrorRecord).dump_python(err, mode="json")` 完全一致）。 |

```python
import anyio
from streamlet import ErrorRecord, RetryPolicy, current_context, node


def default_text() -> str:
    return "EMPTY"


def recover_detail(err: ErrorRecord) -> str:
    raw = current_context().args[0]
    return f"recovered:{err.node_name}:raw={raw}:attempts={err.attempts}"


@node(name="normalize", tags="cpu", timeout=2.0)
def normalize(text: str) -> str:
    return text.strip().upper()


@node(retry=RetryPolicy(max_attempts=2, delay=0.0))
async def fail_or_format(text: str) -> str:
    await anyio.sleep(0)
    if text == "BAD":
        raise ValueError("invalid input")
    return f"[{text}]"


# 1. 通过 .fn 直接单测原始函数
assert normalize.fn("  hi ") == "HI"

# 2. 通过 .with_options() / .with_fallback() 无侵入派生节点
fast_norm = normalize.with_options(timeout=0.5, tags={"cpu", "fast"})
assert fast_norm.spec.timeout == 0.5 and fast_norm.spec.tags == frozenset({"cpu", "fast"})

safe_step = fail_or_format.with_options(name="fmt_step").with_fallback(recover_detail)
assert (fast_norm >> safe_step).run("  ok ") == "[OK]"
assert (fast_norm >> safe_step).run("  bad ") == "recovered:fmt_step:raw=BAD:attempts=2"
assert (fast_norm >> fail_or_format.with_fallback(default_text)).run("bad") == "EMPTY"
```

---

## 2. 流程编排（6 个正交节点，唯一运算符 `>>`）

全部流程仅由 **6 个不可变正交节点**组合而成：`Node`、`Sequence`（唯一运算符 `>>`）、`Parallel`（`parallel`）、`Each`（`each`）、`Route`（`route`）、`Loop`（`loop`）。

### 2.1 顺序串联 `>>`

- `a >> b >> c`：把上一步的返回值作为单个位置参数传给下一步。
- 若下游不收任何位置参数（例如 0 参函数或仅接收可选关键字参数），上游返回值会被忽略，下游照常运行。

```python
from streamlet import node

audit_log: list[str] = []


@node
def log_start(tag: str) -> None:
    audit_log.append(tag)


@node
def greet() -> str:
    return "Hello, world"


@node
def shout(text: str) -> str:
    return text.upper() + "!!"


flow = log_start >> greet >> shout
assert flow.run("init") == "HELLO, WORLD!!"
assert audit_log == ["init"]
```

### 2.2 并行分支 `parallel(a, b)`

- `parallel(a, b)` 把同一份上游输出（或入口参数）并发发给所有分支，按分支顺序收集为原生 `tuple`（支持 1–6 分支精确元组类型推断及任意多分支可变参）。
- **下游自动拆参规则**：当下游必填位置参数个数刚好等于并行分支数（或仅接收 `*args`）时自动拆开传参；否则若下游可接收 1 个位置参数，则把整个 `tuple` 作为单参传入；若不收位置参数则忽略结果。

```python
from streamlet import node, parallel


@node
def double(x: int) -> int:
    return x * 2


@node
def square(x: int) -> int:
    return x * x


@node
def add_two(a: int, b: int, *, bias: int = 0) -> int:
    return a + b + bias


@node
def summarize(pair: tuple[int, int], title: str = "default") -> str:
    return f"{title}:{pair[0]}+{pair[1]}"


assert (parallel(double, square) >> add_two).run(3) == 15
assert (parallel(double, square) >> summarize).run(3) == "default:6+9"
assert parallel(double, square).run(3) == (6, 9)
```

### 2.3 批量并发 `each()`

```python compile-only
def each(body: Flow[OutT], *, concurrency: int | None = None) -> Flow[list[OutT]]: ...
```

- 对上游可迭代对象（拒绝 `str` / `bytes` / `bytearray` / `Mapping`，避免误遍历字符或字典键）并发执行 `body`，返回顺序与输入一致的 `list`。
- 实际并发上限为 `min(each.concurrency, runtime.concurrency)`（忽略 `None`）。

```python
from streamlet import each, node


@node
def triple(x: int) -> int:
    return x * 3


assert each(triple, concurrency=2).run([1, 2, 3, 4]) == [3, 6, 9, 12]
assert each(triple).run([]) == []
```

### 2.4 条件路由 `route()`

```python compile-only
def route(
    branches: Mapping[RouteKey, Flow[OutT]],
    *,
    key: Callable[[Any], Any] | None = None,
    default: Flow[AltT] | None = None,
) -> Flow[OutT | AltT]: ...
```

- `RouteKey` 仅允许 `str | int | bool | Enum`，内部严格隔离 `bool` 与 `int`（`True` 不会误命中 `1`，`False` 不会误命中 `0`）。
- 未传 `key` 时直接用上游值作为路由键并消费它；传入 `key`（支持同步或 `async def`，内部可访问 `current_context()`）时用 `key(upstream)` 选分支并把原始上游值透传给命中的分支。
- 未命中任何分支时走 `default=`；未设置 `default` 时抛出 `RoutingError`。

```python
from streamlet import node, route


@node
def handle_vip(order: dict[str, str]) -> str:
    return f"vip:{order['id']}"


@node
def handle_std(order: dict[str, str]) -> str:
    return f"std:{order['id']}"


router = route(
    {"vip": handle_vip},
    key=lambda o: o["tier"],
    default=handle_std,
)
assert router.run({"id": "1", "tier": "vip"}) == "vip:1"
assert router.run({"id": "2", "tier": "regular"}) == "std:2"
```

### 2.5 有界循环 `loop()`

```python compile-only
def loop(
    body: Flow[OutT],
    *,
    until: Callable[[OutT], Any] | None = None,
    max_steps: int = 100,
    on_exhausted: Literal["return", "raise"] = "return",
) -> Flow[OutT]: ...
```

- 最多重复执行 `body` `max_steps` 轮；每轮结束后若提供 `until`（同步或 `async def`，可访问 `current_context()`），返回真值即停止并返回该轮输出。
- 耗尽 `max_steps` 仍未满足 `until` 时：`on_exhausted="return"` 返回最后一轮结果；`on_exhausted="raise"` 抛出 `LoopExhaustedError(max_steps=..., last_value=...)`。

```python
from streamlet import loop, node
from streamlet.exceptions import LoopExhaustedError


@node
def step(x: int) -> int:
    return x + 10


assert loop(step, until=lambda v: v >= 25, max_steps=5).run(0) == 30
try:
    loop(step, until=lambda v: v >= 100, max_steps=2, on_exhausted="raise").run(0)
except LoopExhaustedError as exc:
    assert exc.max_steps == 2 and exc.last_value == 20
```

### 2.6 动态子流：`Runtime.arun_with(..., state=...)`

需要运行期动态选择子流时，在 `async def` 节点内调用 `await rt.arun_with(subflow, args=..., state=ctx.state)`：
- 子流拥有独立的 `run_id`，同时共享父流的 `ctx.state`；
- 如需关联追踪父子运行，通过 `metadata={"parent_run_id": ctx.run_id}` 传递；
- 在同一调用链中复用正在运行的 `run_id` 会立刻抛出 `FlowDefinitionError`，避免悄悄覆写父流快照或缓存。

---

## 3. 运行、配置、状态、事件与上下文

### 3.1 运行入口边界（单一职责）

| 入口 | 说明 |
|---|---|
| `flow.run(*args, **kwargs)` / `await flow.arun(*args, **kwargs)` | 使用当前活跃运行时（`current_runtime()`）直接运行；`Node` 保留精确 `ParamSpec` 静态类型。 |
| `rt.run(flow, *args, **kwargs)` / `await rt.arun(flow, *args, **kwargs)` | 在指定 `Runtime` 上以业务参数运行。 |
| `rt.run_with(flow, args=(), kwargs=None, *, run_id=None, flow_name=None, metadata=None, state=None)` / `await rt.arun_with(...)` | 显式运行选项的唯一入口；`state=` 允许跨独立 `run_id` 共享 `RunState`。 |
| `with rt:` + `current_runtime()` | 上下文切换当前活跃 `Runtime`；未进入 `with rt:` 时返回模块级默认 `Runtime()`。 |

> `Flow` 与 `Node` 上**不提供** `run_with` / `arun_with`；需要显式传入 `run_id` / `flow_name` / `metadata` / `state` 时，统一调用 `rt.run_with(...)` 或 `current_runtime().run_with(...)`。

### 3.2 `Runtime` 配置字段

```python compile-only
@dataclass(frozen=True, slots=True, kw_only=True)
class Runtime:
    concurrency: int | None = None
    validate: bool = True
    middlewares: Sequence[Middleware] = ()
    executors: Sequence[NodeExecutor] = ()
    default_executor: NodeExecutor = field(default_factory=LocalExecutor)
    strict_tags: bool = False
    store: StateStore = field(default_factory=MemoryStore)
    events: Sequence[EventSink] = ()
```

- `rt.override(**changes)` 等价于 `dataclasses.replace(self, **changes)`，未覆盖 `store` 时沿用同一个存储实例。
- `store` 默认是不设容量上限的 `MemoryStore(max_namespaces=None)`：不写入状态/追踪/缓存时零增长；长驻多租户服务请显式清理 `await rt.store.clear_namespace(f"state:{run_id}")` 或替换为 Redis/SQLite 等外部 `StateStore`。若显式设置 `MemoryStore(max_namespaces=N)` 开启纯 LRU，请注意超出 N 个命名空间时可能淘汰仍在运行的 run 的数据。

### 3.3 扁平 `FlowContext`（`current_context()`）与 `RunState`

在运行中的节点、`fallback` 或控制流回调（`route(key=)` / `loop(until=)`）内调用 `current_context()` 返回扁平只读 `FlowContext`（在节点外调用抛 `LookupError`）：

| 字段 / 方法 | 类型 | 说明 |
|---|---|---|
| `ctx.run_id` | `str` | 当前运行 ID。 |
| `ctx.flow_name` | `str` | 当前流程名（单节点默认节点名，复合流默认 `"flow"`，可由 `run_with(flow_name=...)` 覆盖）。 |
| `ctx.state` | `RunState` | 绑定到 `state:{run_id}` 的读写视图：异步节点用 `await ctx.state.{get, set, delete, keys, clear}`，同步 `def` 节点用 `ctx.state.{get_sync, set_sync, delete_sync, keys_sync, clear_sync}`。 |
| `ctx.metadata` | `Mapping[str, Any]` | `run_with(metadata=...)` 传入的冻结元数据。 |
| `ctx.node_name` | `str` | 当前节点名（控制流回调中为 `""`）。 |
| `ctx.node_path` | `str` | 当前节点路径（如 `"/s0/@fetch"`、`"/s1/$route"`、`"/i0/$loop"`）。 |
| `ctx.attempt` | `int` | 当前尝试序号（从 1 开始；`fallback` 中等于最终失败时的累计尝试次数）。 |
| `ctx.last_error` | `ErrorRecord \| None` | 重试时的上一次错误，或 `fallback` 中触发降级的错误。 |
| `ctx.args` / `ctx.kwargs` | `tuple[Any, ...]` / `Mapping[str, Any]` | 当前叶子收到的位置与关键字参数。 |
| `ctx.remaining_timeout()` | `float \| None` | 距离当前有效 AnyIO 截止时间的剩余秒数；无超时限制时返回 `None`。 |
| `ctx.is_cancelled()` | `bool` | 当前调用已取消或已超时时返回 `True`（同步工作线程可轮询协作退出）。 |

### 3.4 事件与进度快照（`streamlet.events`）

全部 10 种 `EventKind`：
- Flow 级（4）：`flow.started`、`flow.succeeded`、`flow.failed`、`flow.cancelled`
- Node 级（6）：`node.started`、`node.retrying`、`node.fallback`、`node.succeeded`、`node.failed`、`node.cancelled`

`RunTracker(store, *, record_output=True)` 必须显式传入 `StateStore`：
- 每条事件以 `TypeAdapter(...).dump_python(mode="json", fallback=repr)` 单键盲写至 `trace:{run_id}`（`"$flow"` 存 `RunSnapshot`，各 `node_path` 存 `NodeState`），纯 JSON 后端即可端到端运行；
- `flow.started` 先 `clear_namespace(f"trace:{run_id}")`，重跑同一 `run_id` 不残留旧节点；
- 提供 `await tracker.get_run(run_id) -> RunSnapshot | None` 与 `await tracker.clear_run(run_id)`。

---

## 4. 重试、超时语义、校验与断点续跑

### 4.1 固定内核流水线

每次叶子调用固定按以下顺序执行（由外到内）：

`Fallback → 用户 Middlewares → Retry(max_total) → Timeout → Validation → Executor`

用户传入 `Runtime(middlewares=...)` 仅插入在 `Fallback` 内侧、`Retry` 外侧，每次节点调用仅进出 1 次，无法意外关闭重试、超时、校验或兜底。

### 4.2 `RetryPolicy`

```python compile-only
@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_attempts: int = 3
    delay: float = 0.1
    backoff_factor: float = 2.0
    max_delay: float = 30.0
    max_total: float | None = None
    retry_on: tuple[type[Exception], ...] = (Exception,)
    jitter: float = 0.0
    retry_if: Callable[[BaseException], bool] | None = None
```

`should_retry(exc)` 4 条规则：
1. 非 `Exception`，或属于 `FlowDefinitionError` / `InputValidationError` / `RetryExhaustedError` → 绝不重试；
2. 不匹配 `retry_on` → 不重试；
3. 若 `exc.retryable is False`（如 `OutputValidationError`、`RoutingError`），只有 `retry_on` 中显式列出比 `Exception`/`StreamletError` 更具体的类型时才重试；
4. 最后由 `retry_if(exc)` 进一步收窄。

耗尽后抛出 `RetryExhaustedError`，保留 `.attempts`、`.last_exception`、`.attempt_errors`，并在 Python 3.11+ 自动附带截断至最多 10 行的尝试历史 note。

### 4.3 原生 AnyIO 超时与取消语义表

| 场景 | 行为 |
|---|---|
| 单次 `@node(timeout=T)` 超时 | 抛出 `NodeTimeoutError(timeout=T)`（默认可重试）。 |
| `RetryPolicy(max_total=M)` + `@node(timeout=T)` | 每次尝试的 `remaining_timeout()` 自动受剩余总预算约束；总预算到期切断正在进行的尝试并抛出 `RetryExhaustedError(last_exception=NodeTimeoutError(timeout=M))`；退避前若 `now + delay >= deadline` 立即判定耗尽。 |
| 节点超时触发 `fallback`（无外层截止时间） | `fallback` 运行在超时作用域外，不受已过期的单次超时影响，其 `remaining_timeout()` 为 `None`。 |
| 节点超时触发 `fallback` + 外层 `anyio.fail_after(D)` | `fallback` 继承并遵守调用方外层截止时间，超时时调用方收到 `TimeoutError`。 |
| 外层 `anyio.fail_after` 与节点 `timeout` 竞争（含相同截止时间） | 外层调用方取消始终优先，绝不被误判为 `NodeTimeoutError`，且不触发 `fallback`。 |
| 节点业务代码自己抛出内置 `TimeoutError` | 原样传播内置 `TimeoutError`，绝不被误判为 `NodeTimeoutError`。 |
| 节点吞掉 `CancelledError` 后强行返回值 | `CancelScope.cancel_called` 仍捕获超时并抛出 `NodeTimeoutError`。 |
| 同步 `def` 节点内超时 | 线程内 `ctx.remaining_timeout()` 精确递减，`ctx.is_cancelled()` 在超时或外层取消后立即变为 `True`。 |

### 4.4 Pydantic 校验开关与 `CheckpointMiddleware`

- **关闭校验**：全局 `Runtime(validate=False)` / `rt.override(validate=False)`，或逐节点 `@node(validate=False)` / `n.with_options(validate=False)`。
- **断点续跑**：`CheckpointMiddleware(store=None, *, key_fn=None)` 挂载于 `Runtime(middlewares=[CheckpointMiddleware()])`。
  - 默认复用 `call.state.store`（显式传入 `store` 时按 `is not None` 优先使用），命名空间为 `checkpoint:{run_id}`，键默认为 `call.node_path`；
  - 位于 `Fallback` 内侧、`Retry` 外侧，降级值、异常与取消绝不入缓存；
  - 清理缓存请调用 `await rt.store.clear_namespace(f"checkpoint:{run_id}")`；
  - **JSON 存储提示**：当使用纯 JSON 存储后端并命中缓存时，缓存直接返回反序列化后的原始 JSON 数据，下游节点的入参校验会自动完成 `BaseModel` 等类型转换。

```python
import anyio
from streamlet import Runtime, node
from streamlet.plugins import CheckpointMiddleware
from streamlet.storage import MemoryStore

calls = 0


@node
def expensive(x: int) -> int:
    global calls
    calls += 1
    return x * 10


async def main() -> None:
    store = MemoryStore()
    rt = Runtime(store=store, middlewares=[CheckpointMiddleware()])
    assert await rt.arun_with(expensive, args=(3,), run_id="job-1") == 30
    assert await rt.arun_with(expensive, args=(3,), run_id="job-1") == 30
    assert calls == 1

    await store.clear_namespace("checkpoint:job-1")
    assert await rt.arun_with(expensive, args=(3,), run_id="job-1") == 30
    assert calls == 2


anyio.run(main)
```

---

## 5. 异常速查表

| 异常 | 父类 | 默认 `retryable` | 触发时机 | 可被 `fallback` 捕获？ |
|---|---|---|---|---|
| `StreamletError` | `Exception` | `False` | 框架所有异常基类 | 是 |
| `FlowDefinitionError` | `StreamletError` | `False` | 定义错误、参数接线错误、严格标签未匹配、嵌套复用活跃 `run_id` | **否（始终穿透）** |
| `InputValidationError` | `StreamletError` | `False` | 入参个数/类型校验失败、`each()` 收到字符串/字典等非法输入 | 是（绝不重试） |
| `OutputValidationError` | `StreamletError` | `False` | 返回值未通过类型注解校验 | 是（仅显式加入 `retry_on` 时重试） |
| `RoutingError` | `StreamletError` | `False` | `route()` 未命中任何分支且未指定 `default=` | 是 |
| `NodeTimeoutError` | `StreamletError, TimeoutError` | **`True`** | 单次尝试超出 `@node(timeout=...)` 或 `max_total` 到期 | 是（默认重试） |
| `RetryExhaustedError` | `StreamletError` | `False` | 耗尽 `max_attempts` 或 `max_total` | 是（绝不再重试） |
| `LoopExhaustedError` | `StreamletError` | `False` | `loop(on_exhausted="raise")` 耗尽 `max_steps` | 是 |

---

## 6. 子模块导出速查表

每个公开符号仅归属一个模块（去重合计 **45** 个公开符号）；仅根包 `streamlet`（17 个）与 `streamlet.nodes`（8 个）提供 PEP 562 惰性门面再导出。

| 归属模块 | 导出计数 | 精确 `__all__` |
|---|---|---|
| `streamlet.nodes` | 8 | `Each`, `Flow`, `Loop`, `Node`, `Parallel`, `Route`, `RouteKey`, `Sequence` |
| `streamlet.flow` | 5 | `each`, `loop`, `node`, `parallel`, `route` |
| `streamlet.spec` | 3 | `NodeSpec`, `RetryPolicy`, `resolve_node_ref` |
| `streamlet.context` | 4 | `FlowContext`, `NodeCall`, `RunState`, `current_context` |
| `streamlet.exceptions` | 9 | `ErrorRecord`, `FlowDefinitionError`, `InputValidationError`, `LoopExhaustedError`, `NodeTimeoutError`, `OutputValidationError`, `RetryExhaustedError`, `RoutingError`, `StreamletError` |
| `streamlet.storage` | 2 | `MemoryStore`, `StateStore` |
| `streamlet.executors` | 3 | `LocalExecutor`, `NodeExecutor`, `run_node_callable` |
| `streamlet.plugins` | 3 | `CheckpointMiddleware`, `Middleware`, `NextCall` |
| `streamlet.events` | 6 | `EventKind`, `EventSink`, `FlowEvent`, `NodeState`, `RunSnapshot`, `RunTracker` |
| `streamlet.runtime` | 2 | `Runtime`, `current_runtime` |
