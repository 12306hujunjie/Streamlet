# Streamlet API 参考手册

本手册面向日常使用 Streamlet 编写业务的开发者，按**功能维度**完整列出全部顶层接口、常用参数、异常行为与可直接运行的示例。

> 需要编写事件观测、缓存中间件、对接外部存储、切换序列化器、多进程/GPU/JSON Pull Worker 执行器或整图运行器？请移步 **[插件开发指南](插件开发指南.md)**。
> 想了解内部 43 文件（L0–L9 无环反转分层、8 文件纯净 `nodes/` 包与 6 个正交节点、零编译期运行时分发、6 个 1 对 1 对称扩展包与纯 DIP 装配）实现机制？请查阅 **[核心架构设计文档](核心架构设计文档.md)**。

---

## 快速导航

| 我想做什么 | 查看章节 |
|---|---|
| 把普通函数/异步函数/类变成节点，配置重试、超时、兜底、改名与派生选项 | [1. 节点定义：`@node`、`Node` 与节点级 `fallback`](#1-节点定义nodenode-与节点级-fallback) |
| 顺序串联、并行执行、列表批量并发、透传条件路由、有界循环、动态子流 | [2.1 顺序串联](#21-顺序串联-) · [2.2 并行分支](#22-并行分支-parallela-b) · [2.3 批量并发](#23-批量并发-each) · [2.4 条件路由](#24-条件路由-route) · [2.5 有界循环](#25-有界循环-loop) · [2.6 动态子流](#26-动态子流在-async-def-节点内直接-await) |
| 跨步共享状态 `ctx.state`、实时 `run_id` 进度观测与 `Runtime` 配置 | [3. 运行、配置、状态、事件与上下文](#3-运行配置状态事件与上下文) |
| 细调重试退避与总预算、Pydantic 校验、兜底与默认中间件栈 | [4. 重试、超时、校验、兜底与内置中间件](#4-重试超时校验兜底与内置中间件) |
| 查某个异常什么时候触发、能不能被 `fallback` 捕获或重试 | [5. 异常速查表](#5-异常速查表) |
| 查全部子模块导出与进阶扩展包入口 | [6. 子模块速查表](#6-子模块速查表) |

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

用 `@node` 装饰普通同步函数、`async def` 异步函数、`lambda`、闭包或实现了 `__call__`（同步或异步）的可调用对象，即可得到不可变的叶子 `Node`：

```python compile-only
def node(
    fn: Callable[P, R] | None = None,
    /,
    *,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
    metadata: Mapping[str, Any] | None = None,
    fallback: Callable[[], FbT] | Callable[[ErrorRecord], FbT] | None = None,
) -> Node[P, R | FbT]: ...
```

### 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `name` | `str \| None` | 函数名 / 类名 | 节点显示名，用于日志、执行路径（`node_path`）与 `Node.__repr__`。 |
| `tags` | `str \| Iterable[str] \| None` | `None` | 具体能力标签（如 `"gpu"`、`{"gpu", "cuda12"}`），用于把节点分派给匹配的自定义执行器；节点标签禁止包含通配符 `"*"`（`"*"` 仅供 `NodeExecutor.tags` 使用）。 |
| `retry` | `int \| RetryPolicy \| None` | `None` | 重试策略。传整数 `n` 等价于 `RetryPolicy(max_attempts=n)`；传 `RetryPolicy` 可细调退避、抖动、总预算与条件过滤。 |
| `timeout` | `float \| None` | `None` | 单次尝试的超时秒数（正有限浮点数）；超时抛出 `NodeTimeoutError`（`.timeout` 字段一致）。 |
| `metadata` | `Mapping[str, Any] \| None` | `None` | 附着在节点上的只读映射（嵌套 `Mapping` 递归冻结为 `immutables.Map`，保留用户 `list`/`set`/`bytearray` 原类型）；内置约定 `metadata={"validate": False}` 可单独关闭该节点的 Pydantic 校验。 |
| `fallback` | `Callable \| None` | `None` | 节点级兜底函数，支持 **0 参**（`def default() -> T`）或 **1 位置参**（`def recover(err: ErrorRecord) -> T`），同步与 `async def` 均支持；不可调用、`functools.partial`、生成器或需要 `>= 2` 必填位置参数时在定义期即抛 `FlowDefinitionError`。 |

### `Node` 常用属性与派生方法

- **只读属性**：`fn_node.fn`（原始函数，单测时可直接调用）、`fn_node.name`、`fn_node.tags`、`fn_node.retry`、`fn_node.timeout`、`fn_node.metadata`、`fn_node.fallback`、`fn_node.spec`（`fn_node.spec.ref` 暴露只读 `(module, qualname) | None` 函数定位）。
- **`fn_node.with_name(name: str) -> Node[P, R]`**：返回更新了 `spec.name` 的新不可变 `Node`（校验非空字符串），便于在日志和 `node_path` 中区分同一节点的多次复用。
- **`fn_node.with_options(*, name=..., tags=..., retry=..., timeout=..., metadata=...) -> Node[P, R]`**：按需派生新的不可变 `Node`（未传参数保持原样，显式传 `None` 清空对应可选字段，完整保留 `fallback` 与 `ParamSpec` 类型）。
- **`fn_node.with_fallback(fallback) -> Node[P, R | FbT]`**：返回更新了 `spec.fallback` 的新不可变 `Node`（传 `None` 清除兜底），保留完整 `mypy --strict` 联合返回类型推断。
- **不支持直接装饰或作为 `fallback` 的对象**：`functools.partial`、已有的 `Flow` / `Node`、非可调用对象、无法获取签名的 C 内建函数（如 `int`/`range`/`getattr`）、生成器函数与异步生成器函数。

### `ErrorRecord`（传给 1 参 `fallback`、`ctx.node.last_error` 与 `FlowEvent.error`）

| 成员 | 类型 / 签名 | 说明 |
|---|---|---|
| `.type_name` | `str` | 异常完整类名（如 `"builtins.ValueError"`）。 |
| `.type_mro` | `tuple[str, ...]` | 异常父类链完整类名元组。 |
| `.message` | `str` | 异常说明文字。 |
| `.cause` | `ErrorRecord \| None` | 因果链根因（仅反映 `__cause__`/`last_exception`/`__context__`，不再把 `ExceptionGroup.exceptions[0]` 重复塞进 `cause`）。 |
| `.node_name` | `str \| None` | 报错节点名。 |
| `.node_path` | `str \| None` | 报错节点路径（如 `"/s1/@fetch"`、`"/e2/@parse"`）。 |
| `.attempts` | `int` | 实际累计尝试次数（如重试 3 次耗尽时为 `3`，第 2 次遇非重试异常退出时为 `2`）。 |
| `.exception` | `BaseException \| None` | 进程内捕获的原始异常对象（跨进程序列化或事件发射时自动剥离为 `None`）。 |
| `.sub_errors` | `tuple[ErrorRecord, ...]` | 当原异常是 `ExceptionGroup` 时展开的所有子异常记录；普通异常为空元组 `()`。 |
| `.matches(*exc_types)` | `(*type[BaseException]) -> bool` | 判断错误本身、父类链或全部 `sub_errors` 是否匹配指定异常类型。 |
| `.to_exception()` | `() -> RemoteNodeError` | 无损封装为可被调度侧 `RetryPolicy` 与 `FallbackMiddleware` 原生识别的 `RemoteNodeError`（跨进程 Worker 异常桥接）。 |
| `.to_dict()` / `ErrorRecord.from_dict(data)` | `() -> dict[str, Any]` / `(Mapping) -> ErrorRecord` | 纯 JSON 基础类型双向编解码（惰性 Pydantic 严格校验，自动兼容 `MappingProxyType`/`immutables.Map` 并在遇到循环映射时抛 `ValueError`）。 |

```python
import anyio
from streamlet import ErrorRecord, RetryPolicy, current_context, node


def default_text() -> str:
    return "EMPTY"


def recover_detail(err: ErrorRecord) -> str:
    raw = current_context().node.args[0]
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
assert fast_norm.timeout == 0.5 and fast_norm.tags == frozenset({"cpu", "fast"})

safe_step = fail_or_format.with_name("fmt_step").with_fallback(recover_detail)
assert (fast_norm >> safe_step).run("  ok ") == "[OK]"
assert (fast_norm >> safe_step).run("  bad ") == "recovered:fmt_step:raw=BAD:attempts=2"
assert (fast_norm >> fail_or_format.with_fallback(default_text)).run("bad") == "EMPTY"
```

---

## 2. 流程编排（6 个正交节点，唯一运算符 `>>`）

全部流程仅由 **6 个不可变正交节点**组合而成：`Node`、`Sequence`（唯一运算符 `>>`）、`Parallel`（`parallel`）、`Each`（`each`）、`Route`（`route`）、`Loop`（`loop`）。零隐式运算符糖，所有控制流表达清晰一致，直接运行无需额外编译步骤。

### 2.1 顺序串联 `>>`

- `a >> b >> c`：把上一步的返回值作为单个位置参数传给下一步。
- 若下游不收任何位置参数（例如 0 参函数或仅接收可选关键字参数），上游返回值会被安全忽略，下游照常运行。
- 跨步传递多个值统一使用 `ctx.state` 或具名 Pydantic 模型。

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

- `parallel(a, b)` 会把同一份上游输出（或入口参数）并发发给所有分支，按顺序把结果收成原生 `tuple`（普通节点返回原生 `tuple` 绝不会被误拆包）。
- **下游自动拆参规则（保护可选默认参数）**：
  - 当下游**必填位置参数个数刚好等于并行分支数**（例如 `def add_two(a, b, *, bias=0)` 接 2 路并行；拆包同时带可选参数请使用 keyword-only），或者下游**只写了 `*args`**（如 `def collect(*items)`）时，自动拆开传参 `downstream(res_a, res_b)`；
  - 否则若下游可接收 1 个位置参数（例如 `def summarize(pair, title="default")`），则把整个原生 `tuple` `(res_a, res_b)` 作为单参传入；
  - 若下游不收位置参数，则忽略并行结果；其余不匹配情况在走到该节点时抛 `FlowDefinitionError`。
- 局部容错：给任意单个并行分支挂上 `.with_fallback(...)` 即可实现部分失败容忍，不拖垮其他分支。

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


@node
def collect(*items: int) -> list[int]:
    return list(items)


assert (parallel(double, square) >> add_two).run(3) == 15
assert (parallel(double, square) >> summarize).run(3) == "default:6+9"
assert (parallel(double, square) >> collect).run(3) == [6, 9]
assert parallel(double, square).run(3) == (6, 9)
```

### 2.3 批量并发 `each()`

```python compile-only
def each(
    body: Flow[OutT],
    *,
    concurrency: int | None = None,
) -> Flow[list[OutT]]: ...
```

- 接收任意可迭代输入，对每个元素并发执行 `body`，按原顺序返回 `list`；空列表直接返回 `[]`。
- **防误拆保护**：运行时收到 `None`、非可迭代对象、`str`、`bytes`、`bytearray` 或 `Mapping` 会抛出 `InputValidationError`。
- **并发上限**：当节点 `each(..., concurrency=M)` 与 `Runtime(concurrency=N)` 同时设置时，实际并发严格取 `min(M, N)`，避免局部设置突破全局限流保护。
- **批量部分失败**：使用 `each(step.with_fallback(lambda: None))` 或 `each(step.with_fallback(lambda err: err))` 隔离单条失败。

```python
from streamlet import ErrorRecord, InputValidationError, Runtime, each, node


@node
def split_numbers(text: str) -> list[int]:
    return [int(part) for part in text.split(",") if part]


@node
def parse_item(n: int) -> int:
    if n < 0:
        raise ValueError(f"neg:{n}")
    return n * 3


batch = split_numbers >> each(parse_item.with_fallback(lambda err: err), concurrency=2)
out = batch.run("1,-2,3")
assert out[0] == 3 and isinstance(out[1], ErrorRecord) and out[2] == 9

assert Runtime(concurrency=2).run(split_numbers >> each(parse_item), "") == []

try:
    each(parse_item).run("abc")
except InputValidationError:
    pass
else:
    raise AssertionError("Expected InputValidationError")
```

### 2.4 条件路由 `route()`

```python compile-only
def route(
    branches: Mapping[Any, Flow[OutT]],
    *,
    key: Callable[[Any], Any] | None = None,
    default: Flow[_AltT] | None = None,
) -> Flow[OutT | _AltT]: ...
```

- **两种模式**：
  - `key=None`（默认）：直接把上游输出作为路由键并消费掉（命中分支不接收上游值）。
  - `key=callable`（同步或 `async def`，执行时挂载只读 `FlowContext`）：调用 `key(upstream)` 提取路由键，并把**原始上游对象直接透传**给命中的分支（若上游是 `parallel(...)`，`key` 收到原生 `tuple`，分支仍可自动拆包，且 0 参分支自动忽略）。
- **支持的路由键类型与 `bool`/`int` 严格隔离**：`RouteKey = str | int | bool | Enum`（含 `IntEnum`/`StrEnum`/`Flag`）。内部键查找严格隔离 `True`/`1` 与 `False`/`0`（`route({True: yes})` 收到整数 `1` 会抛 `RoutingError`），同时保留 `IntEnum == int` 与 `StrEnum == str`。
- **默认分支与未命中行为**：推荐使用显式 `default=`（亦兼容 `...` 键，二者互斥）；未命中且无默认分支时抛 `RoutingError`（附带 `node_path` 与可用键提示）。

```python
from enum import Enum

from streamlet import RoutingError, node, route


class Tier(Enum):
    VIP = "vip"
    STD = "std"


@node
def load_order(order_id: str) -> dict[str, object]:
    return {"id": order_id, "tier": Tier.VIP if order_id.startswith("V") else Tier.STD}


@node
def handle_vip(order: dict[str, object]) -> str:
    return f"vip:{order['id']}"


@node
def handle_other(order: dict[str, object]) -> str:
    return f"other:{order['id']}"


router = load_order >> route(
    {Tier.VIP: handle_vip},
    key=lambda order: order["tier"],
    default=handle_other,
)
assert router.run("V-1") == "vip:V-1"
assert router.run("U-2") == "other:U-2"

# bool 与 int 严格隔离
bool_router = route({True: handle_vip}, key=lambda x: x)
try:
    bool_router.run(1)
except RoutingError as exc:
    assert exc.node_path == "/$route"
else:
    raise AssertionError("Expected RoutingError")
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

- **至少执行 1 轮**：第 1 轮接收入口参数，第 2 轮起接收上一轮输出，最多执行 `max_steps` 轮；`until` 支持同步和 `async def` 谓词，并在有效 `FlowContext` 内运行（同步谓词可直接读 `current_context().run_id` / `metadata`，读写 `ctx.state` 请用 `async def` 调 `await current_context().state.get(...)`）。
- **`on_exhausted="raise"`**：达到 `max_steps` 仍未满足 `until` 时抛出 `streamlet.exceptions.LoopExhaustedError`（附带 `.max_steps`、`.last_value`、`.node_path`）；若同时未提供 `until`，定义期立刻抛 `FlowDefinitionError`。

```python
import anyio
from streamlet import loop, node
from streamlet.exceptions import LoopExhaustedError


@node
def double(x: int) -> int:
    return x * 2


async def reached_target(val: int) -> bool:
    await anyio.sleep(0)
    return val >= 32


assert loop(double, max_steps=3).run(2) == 16
assert loop(double, until=lambda v: v >= 20, max_steps=10).run(3) == 24
assert anyio.run(loop(double, until=reached_target, max_steps=10).arun, 1) == 32

try:
    loop(double, until=lambda v: v >= 100, max_steps=2, on_exhausted="raise").run(2)
except LoopExhaustedError as exc:
    assert exc.max_steps == 2 and exc.last_value == 8
else:
    raise AssertionError("Expected LoopExhaustedError")
```

### 2.6 动态子流（在 `async def` 节点内直接 `await`）

静态子流直接组合即可（`a >> subflow >> b`、`each(subflow)`、`route({"a": subflow}, key=...)`）。需要运行期动态决策并向子流传参时，在 `async def` 节点内直接调用：
- `await subflow.arun(*args, **kwargs)`：直接强类型传参、开启独立 `run_id` 与隔离的 `ctx.state`；
- `await subflow.arun_with(args=(...), run_id=current_context().run_id)`：直接强类型传参，并与父流程共享同一 `run_id` 和 `ctx.state`；嵌套子流会自动获得 `(*parent_path, f"sub{n}")` 隔离路径前缀（例如 `/@planner/sub0/s0/@step_a`）并在子流 `flow.*` 事件中标注 `node_path` 与 `detail={"nested": True}`，既不提前截断父流 `MemoryEventBus` 订阅、不覆写 `RunTracker` 外层流状态，也不会在连续或并发多次调用同一子流时污染 `CheckpointMiddleware`。
在有界并发 `Runtime(concurrency=N)` 下嵌套调用同样安全畅通、零死锁，且子流返回值照常享受主节点的 Pydantic 输出校验。

```python
from streamlet import Runtime, current_context, node


@node
async def step_a(payload: str) -> str:
    tag = await current_context().state.get("tag", "local")
    return f"A({tag}:{payload})"


@node
def step_b(text: str) -> str:
    return f"B({text})"


@node
async def planner(mode: str, payload: str) -> str:
    ctx = current_context()
    await ctx.state.set("tag", "shared")
    subflow = (step_a >> step_b) if mode == "both" else step_a
    return await subflow.arun_with(args=(payload,), run_id=ctx.run_id)


rt = Runtime(concurrency=2)
with rt:
    assert planner.run("both", "hi") == "B(A(shared:hi))"
    assert planner.run("single", "hi") == "A(shared:hi)"
```

---

## 3. 运行、配置、状态、事件与上下文

### 3.1 `Flow` 常用方法

| 成员 | 说明 |
|---|---|
| `flow.run(*args, **kwargs)` | 使用当前生效的 `Runtime` 同步运行（不可在运行中的事件循环内直接调用，异步环境请用 `await flow.arun(...)`）。 |
| `await flow.arun(*args, **kwargs)` | 使用当前生效的 `Runtime` 异步运行。 |
| `flow.run_with(args=(), kwargs=None, *, run_id=None, flow_name=None, metadata=None)` | 同步运行并指定运行期选项。 |
| `await flow.arun_with(args=(), kwargs=None, *, run_id=None, flow_name=None, metadata=None)` | 异步运行并指定运行期选项。 |
| `repr(flow)` | 输出紧凑可读的流程拓扑表达式（如 `Flow(fetch >> parallel(a, b) >> merge)`）。 |

### 3.2 `Runtime` 构造参数、`from_runner` 与 `override`

```python compile-only
class Runtime:
    def __init__(
        self,
        *,
        concurrency: int | None = None,
        validate: bool | None = None,
        middlewares: Sequence[Middleware] | None = None,
        executors: Sequence[NodeExecutor] = (),
        default_executor: NodeExecutor | None = None,
        strict_tags: bool = False,
        store: StateStore | None = None,
        events: EventSink | Sequence[EventSink] | None = None,
    ) -> None: ...

    @classmethod
    def from_runner(cls, runner: FlowRunner) -> Runtime: ...
```

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `concurrency` | `int \| None` | `None` | 单次运行内的最大并发上限；`None` 表示不限流。 |
| `validate` | `bool \| None` | `None`（默认开启） | 是否启用默认 Pydantic 校验；不能与 `middlewares` 同传。 |
| `middlewares` | `Sequence[Middleware] \| None` | `None` | 自定义中间件列表；推荐用 `default_middlewares(before_retry=..., per_attempt=..., outer=..., after_validation=..., validate=...)` 组合。 |
| `executors` | `Sequence[NodeExecutor]` | `()` | 按 `@node(tags=...)` 路由的自定义执行器列表（支持 `"*"` 通配 tag）。 |
| `default_executor` | `NodeExecutor \| None` | `LocalExecutor()` | 默认执行器。 |
| `strict_tags` | `bool` | `False` | `True` 时未匹配到标签执行器直接抛 `FlowDefinitionError`。 |
| `store` | `StateStore \| None` | `MemoryStore()` | 支撑 `ctx.state`、`RunTracker` 与 `CheckpointMiddleware` 的状态存储后端；默认注入有界 LRU `MemoryStore()`，运行期间自动保护活跃 run 的 `state:{run_id}` 与 `trace:{run_id}` 不被并发短请求驱逐。 |
| `events` | `EventSink \| Sequence[EventSink] \| None` | `None` | 按需挂载的事件接收器（`MemoryEventBus`、`RunTracker`、`LoggingEventSink` 或自定义 `EventSink`）；未传时热路径零分配。 |

- **自定义整图运行器**：通过显式类方法 `Runtime.from_runner(runner)` 包装任意 `FlowRunner`（与本地选项彻底解耦，无互斥参数歧义）。
- **轻量派生 `rt.override(...)`**：支持覆盖 `concurrency`、`validate`（关闭时移除 `PydanticValidationMiddleware`，重新开启时追加至中间件栈最内侧，确保仍位于 `Fallback`/`Retry`/`Timeout`/`per_attempt` 内侧；若在 `after_validation` 中挂载了依赖位于校验内侧的语义缓存插件，重新开启校验请显式传入 `override(middlewares=default_middlewares(after_validation=[...], validate=True))`）、`middlewares`、`executors`、`default_executor`、`strict_tags`、`store`（自动重绑 `RunTracker` 与 `CheckpointMiddleware` 到新存储）和 `events`。
- **只读属性**：`rt.runner` 与 `rt.store`。

### 3.3 `ctx.state`（`RunState`）与 `current_context()`

在任意运行中的 `@node`（以及 `fallback` 回调）内部调用 `ctx = current_context()` 获取只读 `FlowContext`：

| 属性 / 方法 | 返回类型 | 说明 |
|---|---|---|
| `ctx.run_id` / `ctx.name` | `str` | 本次运行 ID 与流程名。 |
| `ctx.metadata` | `Mapping[str, Any]` | 本次运行的只读元数据。 |
| `ctx.state` | `RunState` | 按 `state:{run_id}` 命名空间自动隔离的状态视图（底层调用 `Runtime.store`）。 |
| `ctx.node.path` / `ctx.node.name` / `ctx.node.attempt` | `str` / `str` / `int` | 当前节点路径（如 `"/s0/@fetch"`）、逻辑名与尝试次数（从 `1` 开始）。 |
| `ctx.node.args` / `ctx.node.kwargs` | `tuple[Any, ...]` / `Mapping[str, Any]` | 当前节点收到的只读位置与关键字入参（在 `InputValidationError` 与并发 `parallel()` 下的 `fallback` 中同样精准可用）。 |
| `ctx.node.last_error` | `ErrorRecord \| None` | 重试时的上一次失败记录（或 `fallback` 中触发兜底的错误记录）。 |
| `ctx.node.remaining_timeout()` / `ctx.node.is_cancelled()` | `float \| None` / `bool` | 剩余超时秒数与取消信号检查（基于原生 `threading.Event`）。 |

**`RunState` 对称异步 / 同步接口**（正确区分缺失键返回 `default` 与显式写入的 `None`）：

| 异步接口（`async def` 节点直接 `await`） | 同步接口（普通 `def` 节点线程内直接调用） | 说明 |
|---|---|---|
| `await ctx.state.get(key, default=None)` | `ctx.state.get_sync(key, default=None)` | 读取键；仅当键不存在时返回 `default`。 |
| `await ctx.state.set(key, value)` | `ctx.state.set_sync(key, value)` | 写入键值。 |
| `await ctx.state.delete(key)` | `ctx.state.delete_sync(key)` | 删除键（不存在时为空操作）。 |
| `await ctx.state.keys()` | `ctx.state.keys_sync()` | 返回当前运行中的所有键列表 `list[str]`。 |
| `await ctx.state.clear()` | `ctx.state.clear_sync()` | 清空当前运行的全部状态。 |

**`node_path` 路径段速查**：

| 路径段 | 含义 | 示例 |
|---|---|---|
| `s{i}` / `p{i}` / `$parallel` | 顺序第 `i` 项 / 并行第 `i` 分支 / 并行控制事件点 | `/s0/p1/@fetch`、`/$parallel` |
| `e{i}` / `e*` / `$each` | `each()` 第 `i` 项 / 静态遍历段 / 控制事件点 | `/e0/@item`、`/$each` |
| `i{i}` / `i*` / `$loop` | `loop()` 第 `i` 轮 / 静态遍历段 / 控制事件点 | `/i2/@node`、`/$loop` |
| `r{i}` / `r*` / `$route` | `route()` 第 `i` 分支 / 默认分支 / 路由决策点 | `/r0/@vip`、`/$route` |
| `sub{i}` | 共享 `run_id` 嵌套动态子流第 `i` 次调用前缀 | `/@planner/sub0/@step_a` |
| `@{节点名}` | 叶子节点名（单次 URL 编码） | `/@fetch` |

### 3.4 `streamlet.events`（16 个正交事件与 `run_id` 进度视图）

- **16 个 `EventKind`**：Flow 生命周期（`flow.started` / `flow.succeeded` / `flow.failed` / `flow.cancelled`）、控制流进度（`route.decided` / `parallel.started` / `parallel.finished` / `each.started` / `each.finished` / `loop.step`）、节点生命周期（`node.started` / `node.retrying` / `node.fallback` / `node.succeeded` / `node.failed` / `node.cancelled`，带 `tags` 的节点在 `node.started`/`succeeded`/`failed` 的 `detail["tags"]` 中附带排序标签列表）。
- **尽力而为异常隔离**：框架派发给任意 `EventSink` 时均逐个捕获 `Exception` 并记录 `"streamlet.events"` warning，绝不因观测组件故障丢弃业务返回值、遮蔽业务异常或阻断其他 `EventSink`（`BaseException` 与取消信号照常传播）。
- **`MemoryEventBus(max_runs=1000, max_buffer_size=1024)`**：提供 `get_events(run_id)`、`clear_run(run_id)` 与 `async with bus.subscribe(run_id=None, *, replay=True)` 实时流（指定 `run_id` 时迟到自动回放转实时，慢消费者缓冲区满时仍确保补发顶层终态事件不挂死；同 `run_id` 重跑自动重置历史桶）。
- **`RunTracker(store=None, *, namespace_prefix="trace", record_output=True)`**：按 `"$flow"` / `node_path` / `"$control:{path}"` 单 key 独立盲写零竞态，通过 `await tracker.get_run(run_id)` 返回 `RunSnapshot | None`（含 `status`、`output`、`error`、`nodes: Mapping[str, NodeState]` 与 `controls: Mapping[str, ControlState]`）；同 `run_id` 崩溃或改分支重跑时自动切换 `execution_id` epoch 并清理旧轮残留幽灵节点。
- **`LoggingEventSink(logger_name="streamlet", level=logging.INFO)`**：将所有流/控制/节点事件以紧凑结构化日志输出到标准库 `logging`。

```python
import anyio
from streamlet import Runtime, current_context, node
from streamlet.events import MemoryEventBus, RunTracker

offset = 100


@node(timeout=5.0)
def write_step(x: int) -> int:
    ctx = current_context()
    ctx.state.set_sync("orig", x)
    ctx.state.set_sync("optional_none", None)
    return x + offset


@node
async def read_step(val: int) -> dict[str, object]:
    ctx = current_context()
    return {
        "run_id": ctx.run_id,
        "env": ctx.metadata.get("env"),
        "orig": await ctx.state.get("orig"),
        "none_kept": await ctx.state.get("optional_none", "MISSING"),
        "missing": await ctx.state.get("absent", "MISSING"),
        "val": val,
    }


bus = MemoryEventBus()
tracker = RunTracker()
rt = Runtime(events=[bus, tracker])
res = rt.run_with(
    write_step >> read_step,
    args=(5,),
    run_id="req-001",
    metadata={"env": "prod"},
)
assert res == {
    "run_id": "req-001",
    "env": "prod",
    "orig": 5,
    "none_kept": None,
    "missing": "MISSING",
    "val": 105,
}
snap = anyio.run(tracker.get_run, "req-001")
assert snap is not None and snap.status == "succeeded"
assert len(bus.get_events("req-001")) >= 6
```

---

## 4. 重试、超时、校验、兜底与内置中间件

### 4.1 `RetryPolicy` 参数说明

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

- `max_attempts`（`>= 1`）：最多尝试次数，耗尽后抛 `RetryExhaustedError`（`max_attempts=1` 直接抛原异常）。
- `delay` / `backoff_factor` / `max_delay` / `jitter`：带上限与随机抖动的指数退避（单位：秒，与 `timeout` 命名统一）。
- `max_total`：总重试时间预算（秒）；不仅在重试间隔检查，还会把 `started_at + max_total` 写入截止时钟收窄每次尝试的实际超时预算，即使未配置单次 `timeout` 也能严格截断慢尝试。
- `retry_on` 与 `retry_if`：`OutputValidationError`、`RoutingError`、`LoopExhaustedError` 须显式列入 `retry_on` 才重试；`FlowDefinitionError`、`InputValidationError`、`RetryExhaustedError` 绝对不重试。

### 4.2 开箱 Pydantic 校验与默认中间件栈顺序

默认行为中间件栈由 `default_middlewares(before_retry=(), per_attempt=(), *, outer=(), after_validation=(), validate=True)` 构建，从外到内依次为：

`(*outer, FallbackMiddleware(), *before_retry, RetryMiddleware(), TimeoutMiddleware(), *per_attempt, [PydanticValidationMiddleware()], *after_validation)`

| 内置组件（导入自 `streamlet.plugins` / `streamlet.runtime`） | 默认启用？ | 作用 |
|---|---|---|
| `FallbackMiddleware()` | 是 | 位于 `before_retry` 外侧、`outer` 内侧，使 `CheckpointMiddleware` 绝不缓存降级值；捕获 `Exception`（透传取消及本地/远端 `FlowDefinitionError`），仅重置单步 `timeout=None` 并保留外层截止时钟，通过 `NodeContext.{name, args, kwargs}` 交付原始入参。 |
| `RetryMiddleware()` | 是 | 执行 `RetryPolicy`（原生识别 `RemoteNodeError`），将 `max_total` 联动至 `TimeoutMiddleware`，按每次尝试分配全新原生 `threading.Event()` 并更新 per-leaf `call.latest_attempt`。 |
| `TimeoutMiddleware()` | 是 | 位于 `per_attempt` 外侧，基于 `anyio.CancelScope` + 全新原生 `threading.Event()` 强制单次尝试超时（`NodeTimeoutError`），同步覆盖 `per_attempt` 限流/锁等待并使 `call.remaining_timeout()` 实时递减，不误吞业务 `TimeoutError`。 |
| `PydanticValidationMiddleware(*, validate_outputs=True)` | 是（`validate=True`） | 按函数类型注解自动校验并转换入参（`InputValidationError`）与出参（`OutputValidationError`），支持单参数 `TYPE_CHECKING` 前向引用逐项降级并记 `DEBUG` 日志；可用 `Runtime(validate=False)`、`rt.override(validate=False)` 或 `@node(metadata={"validate": False})` 关闭。 |
| `CheckpointMiddleware(store=None, *, namespace_prefix="checkpoint", key_fn=None, version="", include_args=False, validate_output=True)` | 否（按需挂载） | 挂载到 `before_retry=[checkpoint]`；仅缓存正常返回（绝不缓存 fallback 降级值），命中 JSON 后端缓存时自动按返回注解还原 `BaseModel`/`Enum`/`datetime`/`tuple`/`frozenset`（尊重 `metadata={"validate": False}`）并通过 `call.mark_cached()` 标记观测命中；`Node.hash_tokens()` 剥离 `timeout`/`retry`/`tags` 使调优运维参数不导致断点失效，支持 `version=` 与 `include_args=True`。 |

```python
import logging
from typing import Any

from pydantic import BaseModel

from streamlet import OutputValidationError, RetryPolicy, Runtime, current_context, node
from streamlet.events import LoggingEventSink


class Answer(BaseModel):
    code: int


@node(
    retry=RetryPolicy(
        max_attempts=3,
        delay=0.0,
        retry_on=(OutputValidationError,),
        retry_if=lambda e: "code" in str(e),
    ),
    timeout=2.0,
)
def structured_call(raw: str) -> Answer:
    last_err = current_context().node.last_error
    payload: Any = {"code": "invalid"} if last_err is None else {"code": raw}
    return payload  # type: ignore[no-any-return]


@node(metadata={"validate": False})
def raw_passthrough(x: int) -> int:
    return x


rt = Runtime(events=[LoggingEventSink(level=logging.DEBUG)])
ans = rt.run(structured_call, "200")
assert isinstance(ans, Answer) and ans.code == 200
assert rt.run(raw_passthrough, "not-checked") == "not-checked"  # type: ignore[comparison-overlap]
assert rt.override(validate=False).run(structured_call, "300") == {"code": "invalid"}  # type: ignore[comparison-overlap]
```

---

## 5. 异常速查表

全部 9 个框架异常与 `ErrorRecord` 均定义在 `streamlet.exceptions` 中（共 10 个导出；高频 5 个异常与 `ErrorRecord` 亦由顶层 `streamlet` 导出，顶层严格维持 17 个符号）。

| 异常 | 父类 | 什么时候触发 | `fallback` 能捕获？ | `RetryPolicy` 会重试？ |
|---|---|---|---|---|
| `StreamletError` | `Exception` | 所有框架异常基类（提供 `.node_name`、`.node_path`、`.retryable`） | 是 | 默认否 |
| `FlowDefinitionError` | `StreamletError` | 流程定义、接线或运行配置出错（参数不匹配、非法 `fallback` / `functools.partial`、不可导入节点 `NodeCall.to_dict()`、路由键非法、`on_exhausted="raise"` 缺 `until` 等） | **否（直接穿透）** | **绝对不重试** |
| `InputValidationError` | `StreamletError` | 入参绑定或 Pydantic 入参校验失败，或 `each()` 收到字符串/字典/非可迭代输入 | 是 | **绝对不重试** |
| `OutputValidationError` | `StreamletError` | 节点返回值未通过 Pydantic 校验 | 是 | 仅当显式列入 `retry_on` |
| `RoutingError` | `StreamletError` | `route()` 运行时未命中分支且无默认分支（含 `bool`/`int` 错配） | 是 | 仅当显式列入 `retry_on` |
| `LoopExhaustedError` | `StreamletError` | `loop(..., on_exhausted="raise")` 跑满 `max_steps` 仍未满足 `until`（含 `.max_steps`、`.last_value`） | 是 | 仅当显式列入 `retry_on` |
| `NodeTimeoutError` | `StreamletError, TimeoutError` | 单次节点尝试超出 `@node(timeout=...)` 或 `RetryPolicy.max_total` 剩余预算 | 是 | **是（默认 `retryable=True`）** |
| `RetryExhaustedError` | `StreamletError` | 重试次数或 `max_total` 耗尽仍失败 | 是 | **绝对不重试** |
| `RemoteNodeError` | `StreamletError` | 跨进程/远端 Worker 返回的 `ErrorRecord.to_exception()` 异常包装（携带无损 `.record`） | 按远端异常语义（远端 `FlowDefinitionError` 穿透） | 按远端异常语义（原生匹配 `retry_on` 与 `sub_errors` 递归阻断） |

```python
import anyio
from streamlet import ErrorRecord, InputValidationError, Runtime, node
from streamlet.exceptions import NodeTimeoutError


@node(fallback=lambda err: err)
def need_int(x: int) -> int:
    return x


@node(timeout=0.05, fallback=lambda err: err)
async def slow_node() -> str:
    await anyio.sleep(0.5)
    return "never"


# 1. 入参校验失败可被节点 fallback 捕获，且绝不重试
bad_in = need_int.run("abc")  # type: ignore[arg-type]
assert isinstance(bad_in, ErrorRecord) and bad_in.matches(InputValidationError)

# 2. 单步超时可被节点 fallback 捕获
node_to = slow_node.run()
assert isinstance(node_to, ErrorRecord) and node_to.matches(NodeTimeoutError)


# 3. 外层 anyio.fail_after 取消信号绝不会被 fallback 吞没
async def _with_outer_timeout() -> None:
    try:
        with anyio.fail_after(0.02):
            await Runtime().arun(slow_node)
    except TimeoutError:
        pass
    else:
        raise AssertionError("Outer fail_after must cancel slow_node")


anyio.run(_with_outer_timeout)
```

---

## 6. 子模块速查表

| 模块 | 主要公开导出 | 典型用途 |
|---|---|---|
| `streamlet` | 17 个顶层日常符号（`node`、`Node`、`Flow`、`Runtime`、`RetryPolicy`、`ErrorRecord`、`parallel`、`each`、`route`、`loop`、`current_context`、`RunState` 及 5 个常用异常） | 日常业务编排与运行 |
| `streamlet.flow` | 7 导出（`Flow`、`Node`、`node`、`parallel`、`each`、`route`、`loop`） | 定义节点与 4 个显式组合构建器 |
| `streamlet.nodes` | 8 文件纯净节点包（0 `Protocol`，精确 19 导出）：`Flow`、6 个正交节点类、`RouteKey`、`AnyNode`、`NODE_TYPES`、`walk_nodes`、`iter_children_with_segments`、`flatten_sequence`、`structure_hash`、`default_flow_name`、`format_node_path`、`NodeSpec`、`RetryPolicy`、`NodePath` | 遍历节点树、做穷尽 `match` 分析、计算结构哈希与路径 |
| `streamlet.spec` | 5 导出：`NodeSpec`、`RetryPolicy`、`resolve_node_ref`、`EMPTY_MAPPING`、`NodePath` | 纯值节点配置规格与函数引用解析 |
| `streamlet.serializers` | 5 导出：`Serializer`、`CloudPickleSerializer`、`JsonSerializer(..., default=None)`、`dumps`、`loads` | 可插拔字节序列化 |
| `streamlet.storage` | 2 导出：`StateStore`、`MemoryStore` | 统一状态存储（支撑 `ctx.state`、`RunTracker`、`CheckpointMiddleware`） |
| `streamlet.events` | 11 导出：`EventKind`、`FlowEvent`、`EventSink`、`MemoryEventBus`、`RunTracker`、`RunSnapshot`、`RunStatus`、`NodeState`、`NodeStatus`、`ControlState`、`LoggingEventSink` | 实时事件流（SSE/回放）、`run_id` 全景进度追踪与结构化事件日志 |
| `streamlet.executors` | 6 导出：`NodeExecutor`、`LocalExecutor`、`NodeCall`（含 `mark_cached`/`to_dict`/`from_dict`/`latest_attempt`）、`run_node_callable(..., validate=False, enforce_timeout=False)`、`run_node_callable_sync(..., validate=False, enforce_timeout=False)`、`resolve_node_ref` | 按 `tags` 路由的节点执行器与 JSON/Pickle 远端 Worker 执行原语 |
| `streamlet.plugins` | 15 导出：`Middleware`、`NextCall`、`FlowContext`、`NodeContext`、`RunState`、`current_context`、`use_flow_context`、`NodeCall`、`run_node_callable[_sync]` 与 5 个行为中间件（`FallbackMiddleware`、`RetryMiddleware`、`PydanticValidationMiddleware`、`TimeoutMiddleware`、`CheckpointMiddleware(..., validate_output=True)`） | 编写自定义行为中间件与按需启用断点续跑 |
| `streamlet.runners` | 2 导出：`FlowRunner`、`LocalRunner`（纯 DIP，直收 `Flow[Any]`） | 整图运行器与本地运行器包装 |
| `streamlet.runtime` | 3 导出：`Runtime`、`current_runtime`、`default_middlewares` | 唯一装配总入口与当前运行时管理 |
| `streamlet.exceptions` | 10 导出：全部 9 个框架异常（含 `LoopExhaustedError`、`RemoteNodeError`）+ `ErrorRecord`（含 `.to_exception()`） | 精确异常捕获、错误快照与跨进程异常桥接 |
