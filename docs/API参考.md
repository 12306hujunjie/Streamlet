# Streamlet API 参考手册

本手册面向日常使用 Streamlet 编写业务的开发者，按**功能维度**完整列出全部顶层接口、常用参数、异常行为与可直接运行的示例。

> 需要编写追踪/缓存中间件、对接外部存储、切换序列化器、多进程/GPU 执行器或整图运行器？请移步 **[插件开发指南](插件开发指南.md)**。
> 想了解内部 42 文件（L0–L9 无环反转分层、9 文件纯净 `nodes/` 包与 6 个正交节点、5 个 1 对 1 对称扩展包与纯 DIP 装配）实现机制？请查阅 **[核心架构设计文档](核心架构设计文档.md)**。

---

## 快速导航

| 我想做什么 | 查看章节 |
|---|---|
| 把普通函数/异步函数/类变成节点，配置重试、超时、兜底、改名 | [1. 节点定义：`@node`、`Node` 与节点级 `fallback`](#1-节点定义nodenode-与节点级-fallback) |
| 顺序串联、并行执行、列表批量并发、条件路由、循环、动态子流 | [2.1 顺序串联](#21-顺序串联-) · [2.2 并行分支](#22-并行分支-parallela-b-与-a-b) · [2.3 批量并发](#23-批量并发-each-与-fn-) · [2.4 条件路由](#24-条件路由-route-与-key-branch--default) · [2.5 有界循环](#25-有界循环-loop-与固定次数-flow--n) · [2.6 动态子流](#26-动态子流节点返回-flow) |
| 跨步与跨分支共享运行期状态 `ctx.state` | [3. 运行、配置、状态与上下文](#3-运行配置状态与上下文) |
| 细调重试退避、Pydantic 校验、兜底与内置日志中间件 | [4. 重试、超时、校验、兜底与内置中间件](#4-重试超时校验兜底与内置中间件) |
| 查某个异常什么时候触发、能不能被 `fallback` 捕获或重试 | [5. 异常速查表](#5-异常速查表) |
| 查子模块导出与进阶插件入口 | [6. 子模块速查表](#6-子模块速查表) |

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
    discard_output: bool = False,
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
| `discard_output` | `bool` | `False` | 设为 `True` 时照常执行函数并校验返回值，但不把返回值传给下游（若是流程最后一步则返回 `None`）。 |
| `metadata` | `Mapping[str, Any] \| None` | `None` | 附着在节点上的只读自定义信息；内置约定 `metadata={"validate": False}` 可单独关闭该节点的 Pydantic 校验。 |
| `fallback` | `Callable \| None` | `None` | 节点级兜底函数，支持 **0 参**（`def default() -> T`）或 **1 位置参**（`def recover(err: ErrorRecord) -> T`），同步与 `async def` 均支持；不可调用、生成器或需要 `>= 2` 必填位置参数时在定义期即抛 `FlowDefinitionError`。 |

### `Node` 常用属性与派生方法

- **只读属性**：`fn_node.fn`（原始函数，单测时可直接调用）、`fn_node.name`、`fn_node.tags`、`fn_node.retry`、`fn_node.timeout`、`fn_node.discard_output`、`fn_node.metadata`、`fn_node.fallback`、`fn_node.spec`（`fn_node.spec.ref` 暴露只读 `(module, qualname) | None` 函数定位）。
- **`fn_node.with_name(name: str) -> Node[P, R]`**：返回更新了 `spec.name` 的新不可变 `Node`（校验非空字符串），便于在日志和 `node_path` 中区分同一节点的多次复用。
- **`fn_node.with_fallback(fallback) -> Node[P, R | FbT]`**：返回更新了 `spec.fallback` 的新不可变 `Node`（传 `None` 清除兜底），保留完整 `mypy --strict` 类型推断。
- **不支持直接装饰的对象**：`functools.partial`、已有的 `Flow` / `Node`、非可调用对象、无法获取签名的 C 内建函数（如 `int`/`range`/`getattr`）、生成器函数与异步生成器函数。

### `ErrorRecord`（传给 1 参 `fallback` 与 `ctx.node.last_error`）

| 成员 | 类型 / 签名 | 说明 |
|---|---|---|
| `.type_name` | `str` | 异常完整类名（如 `"builtins.ValueError"`）。 |
| `.type_mro` | `tuple[str, ...]` | 异常父类链完整类名元组。 |
| `.message` | `str` | 异常说明文字。 |
| `.retryable` | `bool` | 是否属于可重试异常。 |
| `.cause` | `ErrorRecord \| None` | 根因异常记录（如 `RetryExhaustedError` 包装的末次原始异常）。 |
| `.node_name` | `str \| None` | 报错节点名。 |
| `.node_path` | `str \| None` | 报错节点路径（如 `"/s1/@fetch"`、`"/e2/@parse"`）。 |
| `.attempts` | `int` | 实际累计尝试次数（如重试 3 次耗尽时为 `3`，第 2 次遇非重试异常退出时为 `2`）。 |
| `.exception` | `BaseException \| None` | 进程内捕获的原始异常对象（跨进程序列化时自动剥离为 `None` 以确保 100% 可序列化）。 |
| `.sub_errors` | `tuple[ErrorRecord, ...]` | 当原异常是 `ExceptionGroup` 时展开的所有子异常记录；普通异常为空元组 `()`。 |
| `.matches(*exc_types)` | `(*type[BaseException]) -> bool` | 判断错误本身、父类链或全部 `sub_errors` 是否匹配指定异常类型。 |
| `.to_dict()` / `ErrorRecord.from_dict(data)` | `() -> dict[str, Any]` / `(Mapping) -> ErrorRecord` | 纯 JSON 基础类型双向编解码（嵌套 `cause`/`sub_errors` 环安全），与 `JsonSerializer` 开箱兼容。 |

```python
import anyio
from streamlet import ErrorRecord, RetryPolicy, node


def default_text() -> str:
    return "EMPTY"


def recover_detail(err: ErrorRecord) -> str:
    return f"recovered:{err.node_name}:attempts={err.attempts}:{err.matches(ValueError)}"


@node(name="normalize", tags="cpu", timeout=2.0)
def normalize(text: str) -> str:
    return text.strip().upper()


@node(retry=RetryPolicy(max_attempts=2, delay_seconds=0.0))
async def fail_or_format(text: str) -> str:
    await anyio.sleep(0)
    if text == "BAD":
        raise ValueError("invalid input")
    return f"[{text}]"


# 1. 通过 .fn 直接单测原始函数
assert normalize.fn("  hi ") == "HI"

# 2. 通过 .with_name() / .with_fallback() 无侵入派生节点
safe_step = fail_or_format.with_name("fmt_step").with_fallback(recover_detail)
assert (normalize >> safe_step).run("  ok ") == "[OK]"
assert (normalize >> safe_step).run("  bad ") == "recovered:fmt_step:attempts=2:False"
assert (normalize >> fail_or_format.with_fallback(default_text)).run("bad") == "EMPTY"
```

---

## 2. 流程编排（6 个正交节点）

全部流程仅由 **6 个不可变正交节点**组合而成：`Node`、`Sequence`（`>>`）、`Parallel`（`parallel`）、`Each`（`each`）、`Route`（`route`）、`Loop`（`loop`）。所有表达式都会在运行前（或手动调用 `.compile()` 时）完成静态接线校验。

### 2.1 顺序串联 `>>`

- `a >> b >> c`：把上一步的返回值作为单个位置参数传给下一步。
- 若下游不收任何位置参数（无参函数），上游返回值会被安全忽略，下游照常运行。
- 若上游设置了 `@node(discard_output=True)`，其返回值不会传给下游（下游使用默认值或无参运行）；跨步传递多个值统一使用 `ctx.state`。

```python
from streamlet import node

audit_log: list[str] = []


@node(discard_output=True)
def log_start(tag: str) -> str:
    audit_log.append(tag)
    return "ignored-downstream"


@node
def greet(name: str = "world") -> str:
    return f"Hello, {name}"


@node
def shout(text: str) -> str:
    return text.upper() + "!!"


flow = log_start >> greet >> shout
assert flow.run("init") == "HELLO, WORLD!!"
assert audit_log == ["init"]
```

### 2.2 并行分支 `parallel(a, b)` 与 `[a, b]`

- `parallel(a, b)` 与内联简写 `[a, b]` 会把同一份上游输出（或入口参数）并发发给所有分支，按顺序把结果收成 `tuple`。
- **下游自动拆参规则（保护可选默认参数）**：
  - 当下游**必填位置参数个数刚好等于并行分支数**（例如 `def add_two(a, b, bias=0)` 接 2 路并行），或者下游**只写了 `*args`**（如 `def collect(*items)`）时，自动拆开传参 `downstream(res_a, res_b)`；
  - 否则若下游可接收 1 个位置参数（例如 `def summarize(pair, title="default")`），则把整个元组 `(res_a, res_b)` 作为单参传入；
  - 若下游不收位置参数，则忽略并行结果；其余不匹配情况在编译时立刻报 `FlowDefinitionError`。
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
def add_two(a: int, b: int, bias: int = 0) -> int:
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

### 2.3 批量并发 `each()` 与 `[fn, ...]`

```python compile-only
def each(
    body: Flow[OutT] | list[Any],
    *,
    concurrency: int | None = None,
) -> Flow[list[OutT]]: ...
```

- 接收任意可迭代输入，对每个元素并发执行 `body`，按原顺序返回 `list`；空列表直接返回 `[]`。
- **防误拆保护**：运行时收到 `None`、非可迭代对象、`str`、`bytes`、`bytearray` 或 `Mapping` 会抛出 `InputValidationError`。
- **并发上限**：未设局部 `concurrency` 时自动遵守 `Runtime(concurrency=N)` 上限。
- **批量部分失败**：使用 `each(step.with_fallback(lambda err: None))` 或 `each(step.with_fallback(lambda err: err))` 隔离单条失败。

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

assert Runtime(concurrency=2).run(split_numbers >> [parse_item, ...], "") == []

try:
    each(parse_item).run("abc")
except InputValidationError:
    pass
else:
    raise AssertionError("Expected InputValidationError")
```

### 2.4 条件路由 `route()` 与 `{key: branch, ...: default}`

```python compile-only
def route(
    branches: Mapping[Any, Flow[OutT]],
    *,
    default: Flow[_AltT] | None = None,
) -> Flow[OutT | _AltT]: ...
```

- **支持的路由键类型**：`RouteKey = str | int | bool | Enum`（含 `IntEnum`/`StrEnum`/`Flag`），定义期拒绝重复键与其他类型。
- **默认分支**：支持 `default=` 参数或在字典里写 `...`（不能同时指定两者）。
- **未命中行为**：无默认分支且未命中时抛 `RoutingError`（附带 `node_path` 与可用键提示）。
- 路由键仅用于选分支，不会传给分支内部；分支需要前置数据时直接从 `ctx.state` 读取。

```python
from enum import Enum

from streamlet import RoutingError, current_context, node, route


class Tier(Enum):
    VIP = "vip"
    STD = "std"


@node
def save_and_key(val: object) -> object:
    current_context().state.set_sync("raw", val)
    return val


@node
def hit_vip() -> str:
    return f"vip:{current_context().state.get_sync('raw')}"


@node
def hit_other() -> str:
    return f"other:{current_context().state.get_sync('raw')}"


router = save_and_key >> route({Tier.VIP: hit_vip}, default=hit_other)
assert router.run(Tier.VIP) == "vip:Tier.VIP"
assert router.run("guest") == "other:guest"

strict_router = save_and_key >> route({"only": hit_vip})
try:
    strict_router.run("missing")
except RoutingError as exc:
    assert exc.node_path == "/s1/$route"
else:
    raise AssertionError("Expected RoutingError")
```

### 2.5 有界循环 `loop()` 与固定次数 `flow * n`

```python compile-only
def loop(
    body: Flow[OutT] | list[Any],
    *,
    until: Callable[[OutT], Any] | None = None,
    max_steps: int = 100,
) -> Flow[OutT]: ...
```

- **至少执行 1 轮**，每轮输出传给下一轮，最多执行 `max_steps` 轮；`until` 支持同步和 `async def` 谓词，返回真值即停止。
- `flow * n`（或 `n * flow`）等价于 `loop(flow, max_steps=n)`。

```python
import anyio
from streamlet import loop, node


@node
def double(x: int) -> int:
    return x * 2


async def reached_target(val: int) -> bool:
    await anyio.sleep(0)
    return val >= 32


assert (double * 3).run(2) == 16
assert loop(double, until=lambda v: v >= 20, max_steps=10).run(3) == 24
assert anyio.run(loop(double, until=reached_target, max_steps=10).arun, 1) == 32
```

### 2.6 动态子流（节点返回 `Flow`）

任何同步或异步 `@node` 都可以返回一个运行时拼装出来的 `Flow`（最大嵌套深度 `64`）。返回的子流共享父运行的 `run_id` 与 `ctx.state`，可通过 `ctx.state` 无缝传递动态参数；若在节点内显式调用 `await subflow.arun(...)`，则开启新的 `run_id` 并拥有独立 `ctx.state`。

```python
from streamlet import Flow, current_context, node


@node
def step_a() -> str:
    payload = str(current_context().state.get_sync("payload"))
    return f"A({payload})"


@node
def step_b(text: str) -> str:
    return f"B({text})"


@node
def planner(mode: str, payload: str) -> Flow[str]:
    current_context().state.set_sync("payload", payload)
    if mode == "both":
        return step_a >> step_b
    return step_a


assert planner.run("both", "hi") == "B(A(hi))"
assert planner.run("single", "hi") == "A(hi)"
```

---

## 3. 运行、配置、状态与上下文

### 3.1 `Flow` 常用方法

| 成员 | 说明 |
|---|---|
| `flow.run(*args, **kwargs)` | 使用当前生效的 `Runtime` 同步运行（不可在运行中的事件循环内直接调用，异步环境请用 `await flow.arun(...)`）。 |
| `await flow.arun(*args, **kwargs)` | 使用当前生效的 `Runtime` 异步运行。 |
| `flow.run_with(args=(), kwargs=None, *, run_id=None, flow_name=None, metadata=None)` | 同步运行并指定运行期选项。 |
| `await flow.arun_with(args=(), kwargs=None, *, run_id=None, flow_name=None, metadata=None)` | 异步运行并指定运行期选项。 |
| `flow.compile()` | 提前静态校验并返回不可变的 `CompiledFlow`（内部走有界弱引用身份缓存）。 |
| `repr(flow)` | 输出紧凑可读的流程拓扑表达式（如 `Flow(fetch >> parallel(a, b) >> merge)`）。 |

### 3.2 `Runtime` 构造参数与只读属性

```python compile-only
class Runtime:
    def __init__(
        self,
        runner: FlowRunner | None = None,
        *,
        concurrency: int | None = None,
        resources: Mapping[str, Any] | None = None,
        validate: bool | None = None,
        middlewares: Sequence[Middleware] | None = None,
        executors: Sequence[NodeExecutor] = (),
        default_executor: NodeExecutor | None = None,
        strict_tags: bool = False,
        store: StateStore | None = None,
        serializer: Serializer | None = None,
    ) -> None: ...
```

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `concurrency` | `int \| None` | `None` | 单次运行内的最大并发上限；`None` 表示不限流。 |
| `resources` | `Mapping[str, Any] \| None` | `None` | 本地依赖注入字典，在节点内通过 `current_context().resource(key)` 读取。 |
| `validate` | `bool \| None` | `None`（默认开启） | 是否启用默认 Pydantic 校验；不能与 `middlewares` 或 `runner` 同传。 |
| `middlewares` | `Sequence[Middleware] \| None` | `None` | 自定义中间件列表；推荐用 `default_middlewares(before_retry=..., per_attempt=...)` 扩展。 |
| `executors` | `Sequence[NodeExecutor]` | `()` | 按 `@node(tags=...)` 路由的自定义执行器列表（支持 `"*"` 通配 tag）。 |
| `default_executor` | `NodeExecutor \| None` | `LocalExecutor()` | 默认执行器。 |
| `strict_tags` | `bool` | `False` | `True` 时未匹配到标签执行器直接抛 `FlowDefinitionError`。 |
| `store` | `StateStore \| None` | `MemoryStore()` | 支撑 `ctx.state`（以及默认不传 `store` 的 `RunTrackerMiddleware`/`CheckpointMiddleware`）的状态存储后端；默认注入线程安全有界 LRU `MemoryStore()`，可通过 `rt.store` 读取或 `rt.override(store=...)` 替换。 |
| `serializer` | `Serializer \| None` | `CloudPickleSerializer()` | 组合根注入的字节序列化器；默认注入 `CloudPickleSerializer()`，可通过 `rt.serializer` 读取或 `rt.override(serializer=...)` 替换。 |
| `runner` | `FlowRunner \| None` | `None` | 自定义整图运行器（不能与上述本地选项混传）。 |

常用只读属性：`rt.runner`、`rt.store`、`rt.serializer`、`rt.concurrency`、`rt.resources`、`rt.middlewares`、`rt.executors`、`rt.default_executor`、`rt.strict_tags`。

### 3.3 `ctx.state`（`RunState`）与 `current_context()`

在任意运行中的 `@node`（以及 `fallback` 回调）内部调用 `ctx = current_context()` 获取只读 `FlowContext`：

| 属性 / 方法 | 返回类型 | 说明 |
|---|---|---|
| `ctx.run_id` / `ctx.name` | `str` | 本次运行 ID 与流程名。 |
| `ctx.metadata` | `Mapping[str, Any]` | 本次运行的只读元数据。 |
| `ctx.resource(key)` | `Any` | 读取 `Runtime(resources=...)` 中的本地资源，缺失抛 `KeyError`。 |
| `ctx.state` | `RunState` | 按 `state:{run_id}` 命名空间自动隔离的状态视图（底层调用 `Runtime.store`）。 |
| `ctx.node.path` / `ctx.node.attempt` | `str` / `int` | 当前节点路径（如 `"/s0/@fetch"`）与尝试次数（从 `1` 开始）。 |
| `ctx.node.last_error` | `ErrorRecord \| None` | 重试时的上一次失败记录（或 `fallback` 中触发兜底的错误记录）。 |
| `ctx.node.remaining_timeout()` / `ctx.node.is_cancelled()` | `float \| None` / `bool` | 剩余超时秒数与取消信号检查。 |

**`RunState` 对称异步 / 同步接口**（正确区分缺失键返回 `default` 与显式写入的 `None`）：

| 异步接口（`async def` 节点直接 `await`） | 同步接口（普通 `def` 节点线程内直接调用） | 说明 |
|---|---|---|
| `await ctx.state.get(key, default=None)` | `ctx.state.get_sync(key, default=None)` | 读取键；仅当键不存在时返回 `default`。 |
| `await ctx.state.set(key, value)` | `ctx.state.set_sync(key, value)` | 写入键值。 |
| `await ctx.state.delete(key)` | `ctx.state.delete_sync(key)` | 删除键（不存在时为空操作）。 |
| `await ctx.state.keys()` | `ctx.state.keys_sync()` | 返回当前运行中的所有键列表 `list[str]`。 |
| `await ctx.state.clear()` | `ctx.state.clear_sync()` | 清空当前运行的全部状态。 |

> **同步桥接说明**：`*_sync` 在 AnyIO 工作线程内通过 `anyio.from_thread.run(...)` 桥接回事件循环，在独立同步远程 Worker 线程内自动回退 `anyio.run(...)`；如果在 `async def` 协程主线程误调 `*_sync`，会立即抛出清晰的 `RuntimeError` 提示改用 `await ctx.state.<method>(...)`。

**`node_path` 路径段速查**：

| 路径段 | 含义 | 示例 |
|---|---|---|
| `s{i}` / `p{i}` | 顺序第 `i` 项 / 并行第 `i` 分支 | `/s0/p1/@fetch` |
| `e{i}` / `e*` | `each()` 第 `i` 项 / 静态通配段 | `/e0/@item`、`/e*/@item` |
| `i{i}` / `i*` | `loop()` 第 `i` 轮 / 静态通配段 | `/i2/@node`、`/i*/@node` |
| `r{i}` / `r*` / `$route` | `route()` 第 `i` 分支 / 默认分支 / 路由决策点 | `/r0/@vip`、`/$route` |
| `@{节点名}` / `$sub` | 叶子节点名 / 动态子流 | `/@plan/$sub/@a` |

```python
from streamlet import Runtime, current_context, node


@node(timeout=5.0)
def write_step(x: int) -> int:
    ctx = current_context()
    ctx.state.set_sync("orig", x)
    ctx.state.set_sync("optional_none", None)
    return x + int(ctx.resource("offset"))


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


rt = Runtime(resources={"offset": 100})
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
```

---

## 4. 重试、超时、校验、兜底与内置中间件

### 4.1 `RetryPolicy` 参数说明

```python compile-only
@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_attempts: int = 3
    delay_seconds: float = 0.1
    backoff_factor: float = 2.0
    max_delay_seconds: float = 30.0
    max_total_seconds: float | None = None
    retry_on: tuple[type[Exception], ...] = (Exception,)
    jitter: float = 0.0
    retry_if: Callable[[BaseException], bool] | None = None
```

- `max_attempts`（`>= 1`）：最多尝试次数，耗尽后抛 `RetryExhaustedError`（`max_attempts=1` 直接抛原异常）。
- `delay_seconds` / `backoff_factor` / `max_delay_seconds` / `jitter`：带上限与随机抖动的指数退避。
- `max_total_seconds`：总重试时间预算；超预算立刻抛 `RetryExhaustedError`。
- `retry_on` 与 `retry_if`：`OutputValidationError` 与 `RoutingError` 须显式列入 `retry_on` 才重试；`FlowDefinitionError`/`InputValidationError`/`RetryExhaustedError`/`UnexpectedAwaitableError` 绝对不重试。

### 4.2 开箱 Pydantic 校验与内置中间件顺序

默认核心中间件栈由 `default_middlewares(before_retry=(), per_attempt=(), *, validate=True)` 构建，从外到内依次为：

`(*before_retry, FallbackMiddleware(), RetryMiddleware(), *per_attempt, [PydanticValidationMiddleware()], TimeoutMiddleware())`

| 内置组件（导入自 `streamlet.plugins` / `streamlet.runtime`） | 默认启用？ | 作用 |
|---|---|---|
| `FallbackMiddleware()` | 是（最外层） | 捕获 `Exception`（透传取消信号、`FlowControlSignal` 与 `FlowDefinitionError`），构造准确 `ErrorRecord` 并调用 `NodeSpec.fallback`（同步走工作线程不阻塞事件循环，返回值不受主节点输出校验误杀）。 |
| `RetryMiddleware()` | 是 | 执行 `RetryPolicy`，维护退避、`last_error` 与 `attempt_errors` 摘要。 |
| `PydanticValidationMiddleware(*, validate_outputs=True)` | 是（`validate=True`） | 按函数类型注解自动校验并转换入参（`InputValidationError`）与出参（`OutputValidationError`）；可用 `Runtime(validate=False)` 或 `@node(metadata={"validate": False})` 关闭。 |
| `TimeoutMiddleware()` | 是 | 强制单次尝试超时（`NodeTimeoutError`），不误吞业务 `TimeoutError`。 |
| `LoggingMiddleware(logger_name="streamlet", level=logging.INFO)` | 否（按需挂载） | 记录节点启动、耗时、挂起、取消与失败日志。 |
| `RunTrackerMiddleware(store=None, *, namespace_prefix="trace", record_output=True)` | 否（按需挂载） | 基于 `StateStore`（`store=None` 时自动复用 `Runtime.store`）以 JSON 友好字典记录每个节点状态快照 `NodeState`（支持 `to_dict`/`from_dict`），重试时精确记录总尝试次数。 |
| `CheckpointMiddleware(store=None, *, namespace_prefix="checkpoint", key_fn=None)` | 否（按需挂载） | 基于 `StateStore`（`store=None` 时自动复用 `Runtime.store`）缓存正常返回节点输出实现同 `run_id` 断点续跑。 |

```python
import logging
from typing import Any

from pydantic import BaseModel

from streamlet import OutputValidationError, RetryPolicy, Runtime, current_context, node
from streamlet.plugins import LoggingMiddleware
from streamlet.runtime import default_middlewares


class Answer(BaseModel):
    code: int


@node(
    retry=RetryPolicy(
        max_attempts=3,
        delay_seconds=0.0,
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


rt = Runtime(
    middlewares=default_middlewares(
        before_retry=[LoggingMiddleware(level=logging.DEBUG)]
    )
)
ans = rt.run(structured_call, "200")
assert isinstance(ans, Answer) and ans.code == 200
assert rt.run(raw_passthrough, "not-checked") == "not-checked"  # type: ignore[comparison-overlap]
assert Runtime(validate=False).run(structured_call, "300") == {"code": "invalid"}  # type: ignore[comparison-overlap]
```

---

## 5. 异常速查表

全部异常、`ErrorRecord` 与 `FlowControlSignal` 均定义在 `streamlet.exceptions` 中（高频 5 个异常与 `ErrorRecord` 亦由顶层 `streamlet` 导出）。

| 异常 / 信号 | 父类 | 什么时候触发 | `fallback` 能捕获？ | `RetryPolicy` 会重试？ |
|---|---|---|---|---|
| `StreamletError` | `Exception` | 所有框架异常基类（提供 `.node_name`、`.node_path`、`.retryable`、`.context`） | 是 | 默认否 |
| `FlowDefinitionError` | `StreamletError` | 流程定义或编译出错（接线不合法、非法 `fallback` 签名、路由键非法、事件循环内误调 `.run()`、有界 `Runtime` 重入等） | **否（直接穿透）** | **绝对不重试** |
| `InputValidationError` | `StreamletError` | 入参绑定或 Pydantic 入参校验失败，或 `each()` 收到字符串/字典/非可迭代输入 | 是 | **绝对不重试** |
| `OutputValidationError` | `StreamletError` | 节点返回值未通过 Pydantic 校验 | 是 | 仅当显式列入 `retry_on` |
| `RoutingError` | `StreamletError` | `route()` 运行时未命中分支且无默认分支 | 是 | 仅当显式列入 `retry_on` |
| `NodeTimeoutError` | `StreamletError, TimeoutError` | 单次节点尝试超出 `@node(timeout=...)` | 是 | **是（默认 `retryable=True`）** |
| `RetryExhaustedError` | `StreamletError` | 重试次数或 `max_total_seconds` 耗尽仍失败 | 是 | **绝对不重试** |
| `UnexpectedAwaitableError` | `StreamletError, TypeError` | 同步 `@node` 或同步 `fallback` 误返协程/awaitable | 是 | **绝对不重试** |
| `FlowControlSignal` | `BaseException` | 非故障控制流暂停信号（如人工审批挂起） | **否（直接穿透）** | **否（直接绕过）** |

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
| `streamlet.flow` | 7 个流程定义符号（`Flow`、`Node`、`node`、`parallel`、`each`、`route`、`loop`） | 定义节点与 4 个组合构建器 |
| `streamlet.nodes` | 9 文件纯净节点包（0 `Protocol`，精确 22 导出）：`Flow`、6 个正交节点类（`Node`/`Sequence`/`Parallel`/`Each`/`Route`/`Loop`）、`RouteKey`、`AnyNode`、`NODE_TYPES`、`CompiledFlow`（`node_specs: Mapping[NodePath, NodeSpec]`）、`PipeMode`、`walk_nodes`、`iter_children_with_segments`、`flatten_sequence`、`structure_hash`、`default_flow_name`、`format_node_path`、`parse_node_path`、`NodeSpec`、`RetryPolicy`、`NodePath` | 遍历节点树、做穷尽 `match` 分析、计算结构哈希与路径 |
| `streamlet.spec` | 5 导出：`NodeSpec`、`RetryPolicy`、`resolve_node_ref`、`EMPTY_MAPPING`、`NodePath` | 纯值节点配置规格与函数引用解析 |
| `streamlet.compiler` | 4 导出：`CompiledFlow`、`PipeMode`、`compile_flow`、`to_static_path` | 静态编译与整图分析 |
| `streamlet.serializers` | 5 导出：`Serializer`、`CloudPickleSerializer`、`JsonSerializer`、`dumps`、`loads` | 可插拔字节序列化 |
| `streamlet.storage` | 2 导出：`StateStore`、`MemoryStore` | 统一状态存储（支撑 `ctx.state`、追踪、断点） |
| `streamlet.executors` | 6 导出：`NodeExecutor`、`LocalExecutor`、`NodeCall`、`run_node_callable`、`run_node_callable_sync`、`resolve_node_ref` | 按 `tags` 路由的节点执行器与远端 Worker 执行原语 |
| `streamlet.plugins` | 19 导出：`Middleware`、`NextCall`、`FlowContext`、`NodeContext`、`RunState`、`current_context`、`use_flow_context`、`NodeCall`、`run_node_callable[_sync]`、5 个核心中间件（`FallbackMiddleware`、`RetryMiddleware`、`PydanticValidationMiddleware`、`TimeoutMiddleware`、`LoggingMiddleware`）与 2 个按需有状态插件（`RunTrackerMiddleware`/`NodeState`/`NodeStatus`、`CheckpointMiddleware`） | 编写中间件与按需启用追踪/断点 |
| `streamlet.runners` | 2 导出：`FlowRunner`、`LocalRunner`（纯 DIP） | 整图运行器与本地运行器包装 |
| `streamlet.runtime` | 3 导出：`Runtime`、`current_runtime`、`default_middlewares` | 唯一装配总入口与当前运行时管理 |
| `streamlet.exceptions` | 10 导出：全部 8 个框架异常 + `FlowControlSignal` + `ErrorRecord` | 精确异常捕获与错误快照 |
