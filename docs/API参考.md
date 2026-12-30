# Streamlet API 参考手册

本手册面向日常使用 Streamlet 编写业务的开发者，按**功能维度**完整列出全部顶层接口、常用参数、异常行为与可直接运行的示例。

> 需要编写追踪/缓存中间件、对接外部存储、多进程/GPU 执行器、整图运行器或自定义扩展节点？请移步 **[插件开发指南](插件开发指南.md)**。
> 想了解内部 34 文件（L0–L9 无环反转分层、5 个对称扩展包 `serializers/` + `storage/` + `executors/` + `plugins/` + `runners/` 与纯 DIP 装配）与统一 `Flow + Node` 实现机制？请查阅 **[核心架构设计文档](核心架构设计文档.md)**。

---

## 快速导航

| 我想做什么 | 查看章节 |
|---|---|
| 把普通函数/异步函数/类变成节点，配置重试、超时、标签 | [1. 节点定义：`@node` 与 `Node`](#1-节点定义node-与-node) |
| 顺序串联、预填参数、并行执行、列表批量并发 | [2.1 顺序与预填参数](#21-顺序串联--与预填参数-nodekv) · [2.2 并行](#22-并行分支-parallela-b-与-a-b) · [2.3 批量并发](#23-批量并发-each-与-fn-) |
| 按返回值走不同分支、跨步引用前面节点的结果 | [2.4 条件路由](#24-条件路由-route-与-key-branch--default) · [2.8 起别名与 `.output` 引用](#28-起别名-aliasname-target-与-output-跨步引用) |
| 异常兜底、批处理失败隔离、循环、动态返回子流程 | [2.5 异常兜底 `\|`](#25-异常兜底--与-caught_error) · [2.6 `safe()` 失败隔离](#26-失败隔离-safeflow-与-result--errorrecord) · [2.7 循环](#27-有界循环-loop-与固定次数-flow--n) · [2.9 动态子流](#29-动态子流节点返回-flow) |
| 配置并发上限、共享资源、整条流程超时、读取上下文 | [3. 运行、配置与上下文](#3-运行配置与上下文) |
| 细调重试退避、Pydantic 校验与内置日志中间件 | [4. 重试、超时、校验与内置日志](#4-重试超时校验与内置日志) |
| 查某个异常什么时候触发、能不能被捕获或重试 | [5. 异常速查表](#5-异常速查表) |
| 查子模块导出与进阶插件入口 | [6. 子模块速查表](#6-子模块速查表) |

日常高频使用的 **20 个公开符号**全部可直接从顶层 `streamlet` 导入：

```python
from streamlet import (
    CAUGHT_ERROR,
    ErrorRecord,
    Flow,
    FlowDefinitionError,
    InputValidationError,
    Node,
    OutputValidationError,
    Result,
    RetryPolicy,
    RoutingError,
    Runtime,
    StreamletError,
    alias,
    current_context,
    each,
    loop,
    node,
    parallel,
    route,
    safe,
)

assert len({node, Node, Flow, Runtime, RetryPolicy, Result, ErrorRecord, parallel, each, route, loop, safe, alias, CAUGHT_ERROR, current_context, StreamletError, FlowDefinitionError, InputValidationError, OutputValidationError, RoutingError}) == 20
```

---

## 1. 节点定义：`@node` 与 `Node`

用 `@node` 装饰普通同步函数、`async def` 异步函数、`lambda`、闭包或实现了 `__call__`（同步或异步）的可调用对象，即可得到可组合的 `Node`：

```python compile-only
def node(
    fn: Callable[P, R] | None = None,
    /,
    *,
    id: str | None = None,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
    discard_output: bool = False,
    metadata: Mapping[str, Any] | None = None,
) -> Node[P, R]: ...
```

### 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `id` | `str \| None` | `"{module}.{qualname}"` | 节点唯一标识。如果同一条流程里出现两个不同配置但 `id` 相同的节点，编译时会报 `FlowDefinitionError`（比如同一流程里放了多个 `lambda` 或同一个可调用类的多个实例，务必显式传不同的 `id=`）。 |
| `name` | `str \| None` | 函数名 / 类名 | 节点显示名，用于日志和执行路径（`node_path`）。 |
| `tags` | `str \| Iterable[str] \| None` | `None` | 能力标签（如 `"gpu"`、`{"gpu", "cuda12"}`），用于把节点分派给匹配的自定义执行器。 |
| `retry` | `int \| RetryPolicy \| None` | `None` | 重试策略。传整数 `n` 等价于 `RetryPolicy(max_attempts=n)`；传 `RetryPolicy` 可细调等待时间、抖动与允许重试的异常类型。 |
| `timeout` | `float \| None` | `None` | 单次尝试的超时秒数（正有限浮点数）；超时抛出 `NodeTimeoutError`。 |
| `discard_output` | `bool` | `False` | 设为 `True` 时照常执行函数并校验返回值，但不把返回值传给下游（如果本身是整个流程的最后一步，则返回 `None`）。 |
| `metadata` | `Mapping[str, Any] \| None` | `None` | 附着在节点上的只读自定义信息；内置约定 `metadata={"validate": False}` 可单独关闭该节点的 Pydantic 校验。 |

### `Node` 常用属性与注意事项

- **执行与单测分工**：`fn_node(x=1)` 是**预填参数**（返回新的 `Flow`），运行流程请调用 `fn_node.run(...)` 或 `await fn_node.arun(...)`；写单元测试想绕开框架直接调用原函数时，调用 `fn_node.fn(...)`。
- **只读属性**：`fn_node.fn`（原始函数）、`fn_node.id`、`fn_node.name`、`fn_node.discard_output`、`fn_node.metadata`、`fn_node.output`（结果引用）、`fn_node.spec`（节点配置）。`Node` 本身即 `Flow` 的叶子子类，无需再解包底层对象。
- **不支持直接装饰的对象**：`functools.partial`（请直接用 `fn_node(k=v)` 预填参数）、已有的 `Flow` / `Node`（直接拼装即可）、非可调用对象、无法获取参数签名的 C 内建函数（如 `int`/`range`/`getattr`）、生成器函数和异步生成器函数（装饰时立即抛 `FlowDefinitionError`）。

```python
import anyio
from streamlet import RetryPolicy, node


@node(name="normalize", tags="cpu", timeout=2.0)
def normalize(text: str) -> str:
    return text.strip().upper()


@node(retry=RetryPolicy(max_attempts=2, delay_seconds=0.0))
async def async_suffix(text: str, suffix: str = "!") -> str:
    await anyio.sleep(0)
    return f"{text}{suffix}"


class Multiplier:
    def __init__(self, factor: int) -> None:
        self.factor = factor

    def __call__(self, x: int) -> int:
        return x * self.factor


times3 = node(id="demo.times3", name="times3")(Multiplier(3))

# 1. 通过 .fn 直接单测原始函数
assert normalize.fn("  hi ") == "HI"
assert times3.fn(4) == 12

# 2. 通过流程运行（同步 / 异步节点自动混排）
assert (normalize >> async_suffix(suffix="?")).run("  ok ") == "OK?"
assert times3.run(5) == 15
```

---

## 2. 流程编排

所有编排表达式都产出不可变的 `Flow` 对象，可以自由嵌套复用，并在运行前（或手动调用 `.compile()` 时）提前检查参数接线是否正确。

### 2.1 顺序串联 `>>` 与预填参数 `node(k=v)`

- `a >> b >> c`：把上一步的返回值作为位置参数传给下一步。
- `node(*args, **kwargs)`：提前填好一部分参数，剩下的未填位置参数由上一步的输出自动补上。
- 如果下游不收任何位置参数（比如无参函数，或者位置参数已经全部预填完毕），上游返回值会被安全忽略，下游照常运行。
- 如果上游设置了 `@node(discard_output=True)`，它的返回值不会传给下游（下游使用默认值或预填参数）。

> **提示（位置参数预填顺序与 `functools.partial` 一致）**：面对不对称双参函数（如 `def sub(a: int, b: int) -> int: return a - b`），`ten >> sub(3)` 会像 `functools.partial(sub, 3)(10)` 一样算成 `sub(3, 10) == -7`（预填位置参数在前，上游结果在后）。日常推荐优先用关键字预填 `ten >> sub(b=3)`（结果 `sub(10, 3) == 7`），一目了然。

```python
from streamlet import node

audit_log: list[str] = []


@node(discard_output=True)
def log_start(tag: str) -> str:
    audit_log.append(tag)
    return "ignored-downstream"


@node
def greet(name: str = "world", prefix: str = "Hello") -> str:
    return f"{prefix}, {name}"


@node
def shout(text: str, marks: int = 1) -> str:
    return text.upper() + "!" * marks


@node
def ten() -> int:
    return 10


@node
def sub(a: int, b: int) -> int:
    return a - b


flow = log_start >> greet(prefix="Hi") >> shout(marks=2)
assert flow.run("init") == "HI, WORLD!!"
assert audit_log == ["init"]

# 位置预填顺序与 functools.partial 一致；推荐优先使用关键字预填
assert (ten >> sub(3)).run() == -7
assert (ten >> sub(b=3)).run() == 7
```

### 2.2 并行分支 `parallel(a, b)` 与 `[a, b]`

- `parallel(a, b)` 与内联简写 `[a, b]` 都会把同一份上游输出（或入口参数）并发发给所有分支，按顺序把结果收成 `tuple`。
- **下游自动拆参规则（保护可选默认参数）**：
  - 当下游**必填位置参数个数刚好等于并行分支数**（例如 `def add_two(a, b, bias=0)` 接 2 路并行），或者下游**只写了 `*args`**（没有其他未填命名位置参数，如 `def collect(*items)`）时，自动拆开传参 `downstream(res_a, res_b)`；**绝不会拿带默认值的可选位置参数来凑数**；
  - 否则如果下游可以接收 1 个位置参数（例如 `def summarize(pair, title="default")`），就把整个结果元组 `(res_a, res_b)` 作为单个参数传进去，默认参数保持不变；
  - 如果下游不收位置参数，则忽略并行结果；其余接不上的情况在编译时立刻报 `FlowDefinitionError`。
- **怎么选**：想要完整类型推断、独立运行、预填入口参数或和 `|` / `safe()` 组合时，优先用 `parallel()` / `each()` / `route()`；在 `>>` 管道中间图省事可以用 `[a, b]`、`[fn, ...]`、`>> {...}` 简写（注意路由字典 `{...}` 只能写在 `>>` 右侧）。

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


# 必填位置参数刚好是 2 个：自动拆开传参，保留可选默认值 bias=0
assert (parallel(double, square) >> add_two).run(3) == 15

# 只有 1 个必填位置参数：把整个元组传给 pair，不覆盖 title="default"
assert (parallel(double, square) >> summarize).run(3) == "default:6+9"

# 只写了 *args：自动拆开传任意路并行结果
assert (parallel(double, square) >> collect).run(3) == [6, 9]

# 直接作为终点运行：返回 tuple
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

- `each(body, concurrency=N)` 是带完整类型提示的独立函数（返回 `Flow[list[OutT]]`），可以直接 `.run()` / `.arun()`，也能用 `concurrency` 指定这一步的最大并发数（传非正整数时立即抛 `FlowDefinitionError`）；`[fn, ...]` 是不带局部并发参数的简写。
- 接收任意可迭代输入，对每个元素并发执行 `body`，按原顺序返回 `list`；空列表直接返回 `[]`。
- **防误拆保护**：为避免把字符串拆成单个字符或把字典拆成键名，运行时如果收到 `None`、非可迭代对象、`str`、`bytes`、`bytearray` 或 `Mapping`（如 `dict`），会抛出 **`InputValidationError`**（绝对不会重试，但可被 `safe()` 或 `|` 兜底捕获）。
- **并发上限**：没设局部 `concurrency` 时，自动遵守 `Runtime(concurrency=N)` 的并发上限。

```python
from streamlet import InputValidationError, Runtime, each, node, safe


@node
def split_numbers(text: str) -> list[int]:
    return [int(part) for part in text.split(",") if part]


@node
def triple(n: int) -> int:
    return n * 3


@node
def return_str(text: str) -> str:
    return text


# 步骤级并发限流 + 直接独立运行
batch = split_numbers >> each(triple, concurrency=2)
assert batch.run("1,2,3,4") == [3, 6, 9, 12]
assert each(triple, concurrency=2).run([2, 5]) == [6, 15]

# 简写 [fn, ...] 配合 Runtime(concurrency=...)
assert Runtime(concurrency=2).run(split_numbers >> [triple, ...], "") == []

# 传入字符串会报 InputValidationError，可被 safe() 隔离
bad = safe(return_str >> each(triple)).run("abc")
assert not bad.ok and bad.error is not None
assert bad.error.matches(InputValidationError)
```

### 2.4 条件路由 `route()` 与 `{key: branch, ...: default}`

```python compile-only
def route(
    branches: Mapping[Any, Flow[OutT]],
    *,
    default: Flow[_AltT] | None = None,
) -> Flow[OutT | _AltT]: ...
```

- `route({k1: b1, k2: b2}, default=fallback)` 是带完整类型提示的独立函数，可单独运行或任意组合；`upstream >> {k1: b1, k2: b2, ...: fallback}` 是内联简写（`{...}` 只能放在 `>>` 右侧）。
- **精确键匹配**：严格区分 `bool` 和 `int`（`True` 不会误匹配 `1`，`False` 不会误匹配 `0`），也支持 `None` 作为键。
- **默认分支**：可以用 `default=` 参数或在字典里写 `...` 指定默认分支，但不能同时写两个（会报 `FlowDefinitionError`）。
- **未命中行为**：没有默认分支且运行时找不到匹配键时，抛出 **`RoutingError`**（带 `node_path`；默认不重试，但可被 `safe()` 和 `|` 捕获，也可以写进 `RetryPolicy(retry_on=(RoutingError,))` 显式允许重试）。
- 路由键本身只用于选分支，不会自动传给分支里的步骤；如果分支需要前面步骤的数据，配合 `alias()` + `.output` 传入即可。

```python
from streamlet import RoutingError, node, route, safe


@node
def identity(val: object) -> object:
    return val


@node
def hit(label: str) -> str:
    return label


router = identity >> route(
    {
        1: hit(label="int-one"),
        None: hit(label="is-none"),
    },
    default=hit(label="other"),
)

assert router.run(1) == "int-one"
# 严格区分 bool 和 int：True 不会误命中 1
assert router.run(True) == "other"
assert router.run(None) == "is-none"
assert router.run("x") == "other"

# 无默认分支且未命中时抛 RoutingError，可被 safe() 捕获
strict_router = identity >> route({"vip": hit(label="VIP")})
miss = safe(strict_router).run("guest")
assert not miss.ok and miss.error is not None
assert miss.error.matches(RoutingError)
```

### 2.5 异常兜底 `|` 与 `CAUGHT_ERROR`

- `primary | fallback`：当 `primary` 抛出可捕获业务异常时，转去执行 `fallback`。
- `primary | {ExcA: handler_a, (ExcB, ExcC): handler_b, ...: default}`：按异常类型或异常元组精准分派，`...` 表示兜底分支。
- **链式兜底**：`a | {ValueError: b} | c` 会先由内层按类型匹配，没匹配上或 `b` 自己报错时会继续交由外层 `c` 兜底。
- **自动穿透重试包装**：如果主步骤配了重试并在次数耗尽后抛出 `RetryExhaustedError`，`|` 既可以匹配 `RetryExhaustedError`，也能直接匹配里面包装的原始异常类型（如 `ConnectionError`）。
- **拿到异常详情**：在兜底步骤预填参数时传入 `CAUGHT_ERROR` 占位符（如 `recover(err=CAUGHT_ERROR)`），运行时会自动替换成 `ErrorRecord`；同时主步骤原本收到的入参或上游数据依然会传给兜底步骤。`CAUGHT_ERROR` 必须直接作为参数传进去，不能塞在 `list`/`dict`/`tuple` 等容器里（否则立即抛 `FlowDefinitionError`）。

```python
from streamlet import CAUGHT_ERROR, ErrorRecord, RetryPolicy, node


@node(
    retry=RetryPolicy(
        max_attempts=2, delay_seconds=0.0, retry_on=(ConnectionError,)
    )
)
def fetch_remote(key: str) -> str:
    if key == "net":
        raise ConnectionError("unreachable")
    if key == "bad":
        raise ValueError("invalid key")
    return f"data:{key}"


@node
def use_cache(key: str, err: ErrorRecord) -> str:
    # 即使重试耗尽包装成 RetryExhaustedError，依然能命中 ConnectionError 分支
    return f"cached:{key}:exhausted={'RetryExhaustedError' in err.type_name}"


@node
def handle_bad(key: str, err: ErrorRecord) -> str:
    return f"bad:{key}:{err.message}"


@node
def final_default(key: str) -> str:
    return f"default:{key}"


resilient = (
    fetch_remote
    | {
        ConnectionError: use_cache(err=CAUGHT_ERROR),
        (ValueError, KeyError): handle_bad(err=CAUGHT_ERROR),
    }
    | final_default
)

assert resilient.run("net") == "cached:net:exhausted=True"
assert resilient.run("bad") == "bad:bad:invalid key"
assert resilient.run("ok") == "data:ok"
```

### 2.6 失败隔离 `safe(flow)` 与 `Result` / `ErrorRecord`

`safe(target)` 把任意流程包装成不会因普通业务异常中断的 `Flow[Result[T]]`，非常适合和 `each(safe(step))` 一起做批量容错。

**`Result[T]` 成员**：

| 成员 | 类型 / 签名 | 说明 |
|---|---|---|
| `.ok` | `bool` | 成功为 `True`，失败为 `False`。 |
| `.value` | `T \| None` | 成功时的返回值；失败时为 `None`。 |
| `.error` | `ErrorRecord \| None` | 失败时的错误记录；成功时为 `None`。 |
| `.unwrap()` | `() -> T` | 成功时返回 `.value`；失败时抛出 `StreamletError`。 |
| `.unwrap_or(default)` | `(D) -> T \| D` | 成功时返回 `.value`（即使值为 `None` 也不回退）；失败时返回 `default`。 |
| `.unwrap_error()` | `() -> ErrorRecord` | 失败时返回 `.error`；成功时抛出 `ValueError`。 |

**`ErrorRecord` 成员**：

| 成员 | 类型 / 签名 | 说明 |
|---|---|---|
| `.type_name` | `str` | 异常完整类名（如 `"builtins.ValueError"`）。 |
| `.type_mro` | `tuple[str, ...]` | 异常父类链完整类名元组。 |
| `.message` | `str` | 异常说明文字。 |
| `.retryable` | `bool` | 是否属于可重试异常。 |
| `.cause` | `ErrorRecord \| None` | 根因异常记录（如果有）。 |
| `.node_name` | `str \| None` | 报错的节点名（所有节点内抛出的异常均自动无污染归因，含普通 `ValueError` 等）。 |
| `.node_path` | `str \| None` | 报错节点路径（所有节点异常与 `RoutingError` 均自动填充，含 `sub_errors` 叶子项）。 |
| `.sub_errors` | `tuple[ErrorRecord, ...]` | 当原异常是 `ExceptionGroup` 时展开的所有子异常记录；普通异常为空元组 `()`。 |
| `.matches(*exc_types)` | `(*type[BaseException]) -> bool` | 判断这个错误本身或其父类是否匹配指定异常类型；若 `.sub_errors` 非空，当全部子异常都匹配时也返回 `True`。 |

```python
from streamlet import Result, node, safe


@node
def divide_100(n: int) -> float:
    return 100 / n


ok_res: Result[float] = safe(divide_100).run(4)
err_res: Result[float] = safe(divide_100).run(0)

assert ok_res.ok and ok_res.unwrap() == 25.0
assert ok_res.unwrap_or(0.0) == 25.0
assert not err_res.ok
assert err_res.unwrap_or(-1.0) == -1.0
err = err_res.unwrap_error()
assert err.matches(ZeroDivisionError, ArithmeticError)
assert err.node_name == "divide_100" and err.node_path == "/safe/@divide_100"
```

### 2.7 有界循环 `loop()` 与固定次数 `flow * n`

```python compile-only
def loop(
    body: Flow[OutT] | list[Any],
    *,
    until: Callable[[OutT], Any] | None = None,
    max_steps: int = 100,
) -> Flow[OutT]: ...
```

- **至少执行 1 轮**，每一轮的输出自动传给下一轮，最多执行 `max_steps` 轮。
- `until` 接收每轮输出，支持同步函数和 `async def` 异步函数，返回真值即停下并返回该轮结果。
- `flow * n`（或 `n * flow`）是固定重复 `n` 次的简写（`n >= 1`，等价于 `loop(flow, max_steps=n)`）。

```python
import anyio
from streamlet import loop, node


@node
def double(x: int) -> int:
    return x * 2


async def reached_target(val: int) -> bool:
    await anyio.sleep(0)
    return val >= 32


# 固定重复 3 次：2 -> 4 -> 8 -> 16
assert (double * 3).run(2) == 16

# 同步停止条件
assert loop(double, until=lambda v: v >= 20, max_steps=10).run(3) == 24

# 异步停止条件
assert anyio.run(loop(double, until=reached_target, max_steps=10).arun, 1) == 32
```

### 2.8 起别名 `alias("name", target)` 与 `.output` 跨步引用

- 在顺序流程中，前面任意节点的结果都可以用 `target.output` 传给后面节点，例如 `downstream(orig=target.output)`。`.output` 必须直接作为参数传入，不能嵌套在 `list`/`dict`/`tuple` 等容器里（否则立即抛 `FlowDefinitionError`）。
- **给节点起别名方便后面引用结果**：如果同一个 `@node` 在流程中用了多次，直接写 `fn_node.output` 会分不清要哪一次的结果，编译时立刻报 `FlowDefinitionError`；用 `alias("name", fn_node)` 分别起个别名即可区分。
- **引用范围检查**：不能引用流程之外、还没执行到、兄弟条件分支里、或者 `discard_output=True` 节点的 `.output`，这些错误都会在 `.compile()` 或运行前立刻拦截。

```python
from streamlet import FlowDefinitionError, alias, node


@node
def add_one(x: int) -> int:
    return x + 1


@node
def combine(latest: int, first: int, second: int) -> tuple[int, int, int]:
    return (first, second, latest)


# 同一个 add_one 用两次，用 alias() 起别名区分结果
s1 = alias("first", add_one)
s2 = alias("second", add_one)
flow = s1 >> s2 >> add_one >> combine(first=s1.output, second=s2.output)
assert flow.run(10) == (11, 12, 13)

# 没起别名直接引用重复步骤会在编译时报错
try:
    (
        add_one >> add_one >> combine(first=add_one.output, second=add_one.output)
    ).compile()
except FlowDefinitionError as exc:
    assert "Ambiguous .output" in str(exc)
```

### 2.9 动态子流（节点返回 `Flow`）

任何同步或异步 `@node` 都可以返回一个现拼出来的 `Flow`（例如 Agent 根据模型回复动态决定后面要调用哪些工具）。运行时会自动编译并执行这段子流，把子流的最终结果当作该节点的输出（最大嵌套深度 64 层）。

> **提示**：动态子流启动时没有默认入口参数，请用 `step(arg=...)` 把动态数据预填到返回的子流上。在中间件和追踪视角下，工厂节点返回 `Flow` 时它自身就结束了，随后运行器会在 `/<节点名>/$sub/...` 路径下执行子流。

```python
from streamlet import Flow, node


@node
def step_a(text: str) -> str:
    return f"A({text})"


@node
def step_b(text: str) -> str:
    return f"B({text})"


@node
def planner(mode: str, payload: str) -> Flow[str]:
    if mode == "both":
        return step_a(text=payload) >> step_b
    return step_a(text=payload)


assert planner.run("both", "hi") == "B(A(hi))"
assert planner.run("single", "hi") == "A(hi)"
```

---

## 3. 运行、配置与上下文

### 3.1 `Flow` 常用方法与属性

| 成员 | 说明 |
|---|---|
| `flow.run(*args, **kwargs)` | 使用当前生效的 `Runtime` 同步运行（不能在运行中的异步事件循环里直接调用，异步环境请用 `await flow.arun(...)`）。 |
| `await flow.arun(*args, **kwargs)` | 使用当前生效的 `Runtime` 异步运行。 |
| `flow.run_with(args=(), kwargs=None, *, run_id=None, flow_name=None, metadata=None, flow_timeout=None)` | 使用当前生效的 `Runtime` 同步运行并指定运行期选项（等价于 `current_runtime().run_with(flow, ...)`）。 |
| `await flow.arun_with(args=(), kwargs=None, *, run_id=None, flow_name=None, metadata=None, flow_timeout=None)` | 使用当前生效的 `Runtime` 异步运行并指定运行期选项。 |
| `flow.compile()` | 提前检查流程接线并返回不可变的 `CompiledFlow`（内部经有界弱引用身份缓存复用纯值计划，重复调用零泄漏低开销）。 |
| `repr(flow)` | 输出紧凑可读的流程拓扑表达式（如 `Flow(fetch >> parallel(a, b) >> merge)`，不打印预填参数值以防泄露或报错）。 |
| `flow.output` | 获取该节点的结果引用（供下游跨步传参使用）。 |

### 3.2 `Runtime` 构造参数与只读属性

`Runtime` 是**不可变**的运行时配置对象，可以安全地在多个协程或线程之间共享。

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
        extensions: Mapping[str, ExtensionHandler] | None = None,
    ) -> None: ...
```

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `concurrency` | `int \| None` | `None` | 单次运行内的最大并发上限（同时约束并行分支、批量并发和节点执行）；`None` 表示不限流。 |
| `resources` | `Mapping[str, Any] \| None` | `None` | 本地依赖注入字典（如数据库连接池、锁、HTTP 客户端），在节点内用 `current_context().resource(key)` 读取。注意这些本地资源在跨进程传输时会自动清空，远端 Worker 按需自行注入。 |
| `validate` | `bool \| None` | `None`（默认开启） | 是否启用默认 Pydantic 输入/输出校验；不能与 `middlewares` 或自定义 `runner` 同时传入（否则抛 `FlowDefinitionError`）。 |
| `middlewares` | `Sequence[Middleware] \| None` | `None` | 完全自定义中间件列表（从外到内依次执行）；传 `()` 可清空全部中间件；推荐用 `default_middlewares(before_retry=..., per_attempt=...)` 在默认列表上增删。 |
| `executors` | `Sequence[NodeExecutor]` | `()` | 按 `@node(tags=...)` 路由的自定义执行器列表（详见[插件开发指南](插件开发指南.md)）。 |
| `default_executor` | `NodeExecutor \| None` | `LocalExecutor()` | 无标签节点或没找到更匹配执行器时的默认执行器。 |
| `strict_tags` | `bool` | `False` | 设为 `True` 时，带 `tags` 的节点若找不到匹配执行器会直接抛 `FlowDefinitionError`，不会静默回退到本地。 |
| `extensions` | `Mapping[str, ExtensionHandler] \| None` | `None` | 自定义 `extension(kind, ...)` 节点的处理器映射。 |
| `runner` | `FlowRunner \| None` | `None` | 接管整条流程执行的自定义运行器（不能与上述本地选项混传）。 |

常用只读属性：`rt.runner`、`rt.concurrency`、`rt.resources`、`rt.middlewares`、`rt.executors`、`rt.default_executor`、`rt.strict_tags`、`rt.extensions`。

### 3.3 `with rt:`、`rt.override(...)` 与 `run_with()` / `arun_with()`

- **`with rt:`**：在 `with` 代码块内临时把 `rt` 设为默认运行时，代码块里直接调 `flow.run()` / `await flow.arun()` 就会自动用它（支持嵌套）。
- **`rt.override(...)`**：基于现有 `Runtime` 生成一个新的不可变实例，只覆盖传入的选项（不能同时传 `middlewares` 和 `validate`）。传 `override(default_executor=None)` 会恢复默认 `LocalExecutor()`；传 `override(validate=False)` 或 `override(validate=True)` 会在保留自定义中间件的前提下精准增删校验中间件。
- **`rt.run(flow, *args, **kwargs)` / `await rt.arun(...)`**：最常用的运行方法，所有参数原样传给业务流程，不用担心和框架选项重名。
- **`rt.run_with(flow, args=(), kwargs=None, *, run_id=None, flow_name=None, metadata=None, flow_timeout=None)`**（以及异步版 **`arun_with()`**）：需要自定义 `run_id`、`flow_name`、业务 `metadata` 或整条流程超时 `flow_timeout` 时使用。

### 3.4 运行期上下文 `current_context()`

在任意运行中的 `@node` 内部调用 `current_context()` 可以拿到只读的 `FlowContext`（在 `@node` 外部调用会抛 `LookupError`）：

| 属性 / 方法 | 返回类型 | 说明 |
|---|---|---|
| `ctx.run_id` | `str` | 本次运行的唯一 ID（未指定时自动生成 UUID hex）。 |
| `ctx.name` | `str` | 当前流程名（可通过 `run_with(..., flow_name=...)` 指定）。 |
| `ctx.metadata` | `Mapping[str, Any]` | 本次运行传入的只读元数据字典（并行节点间请勿原地修改里面的列表等可变值）。 |
| `ctx.resource(key)` | `Any` | 读取 `Runtime(resources=...)` 里的资源，找不到抛 `KeyError`。 |
| `ctx.node.path` | `str` | 当前节点在流程中的唯一路径（如 `"/s0/@fetch"`）。 |
| `ctx.node.attempt` | `int` | 当前是第几次尝试（从 `1` 开始计数）。 |
| `ctx.node.last_error` | `ErrorRecord \| None` | 本次重试前的上一次失败记录（首次尝试为 `None`，重试后下游节点和动态子流均重置为 `None`），便于在重试时读取失败原因自愈；中间件侧可通过 `call.last_error` 读取。 |
| `ctx.node.remaining_timeout()` | `float \| None` | 当前尝试还剩多少超时秒数；没有超时限制时为 `None`。 |
| `ctx.node.is_cancelled()` | `bool` | 是否已经收到取消或超时信号（适合同步长任务定期检查并主动退出）。 |

**`node_path` 路径段速查**（用于读懂 `ctx.node.path`、`call.node_path` 与日志中的节点路径）：

| 路径段 | 含义 | 示例 |
|---|---|---|
| `s{i}` / `p{i}` | 顺序第 `i` 项 / 并行第 `i` 分支 | `/s0/p1/@fetch` |
| `e{i}` / `e*` | `each()` 第 `i` 项 / 静态通配段 | `/e0/@item`、`/e*/@item` |
| `i{i}` / `i*` | `loop()` 第 `i` 轮 / 静态通配段 | `/i2/@node`、`/i*/@node` |
| `r{i}` / `r*` / `$route` | `route()` 第 `i` 分支 / 默认分支 / 路由决策点 | `/r0/@vip`、`/$route` |
| `try` / `fb{i}` / `fb*` | `\|` 主分支 / 第 `i` 异常兜底 / 默认兜底 | `/fb0/@recover` |
| `n[别名]` / `@{节点名}` | `alias()` 别名段 / 叶子节点名 | `/n[order]/@parse` |
| `safe` / `$sub` / `x[k:n]` | `safe()` / 动态子流 / `extension()` | `/safe/@call`、`/@plan/$sub/@a` |

```python
from streamlet import Runtime, current_context, node


@node(timeout=5.0)
def inspect_runtime(x: int) -> dict[str, object]:
    ctx = current_context()
    rem = ctx.node.remaining_timeout()
    offset = int(ctx.resource("offset"))
    return {
        "run_id": ctx.run_id,
        "flow": ctx.name,
        "env": ctx.metadata.get("env"),
        "value": x + offset,
        "path": ctx.node.path,
        "attempt": ctx.node.attempt,
        "has_budget": rem is not None and rem > 0,
        "cancelled": ctx.node.is_cancelled(),
    }


base_rt = Runtime(resources={"offset": 10})
prod_rt = base_rt.override(resources={"offset": 100})

# 1. 用 with rt: 切换默认运行时
with base_rt:
    r1 = inspect_runtime.run(5)
    assert r1["value"] == 15

# 2. 用 run_with() 指定 run_id / flow_name / metadata / flow_timeout
r2 = prod_rt.run_with(
    inspect_runtime,
    args=(5,),
    run_id="req-001",
    flow_name="billing-job",
    metadata={"env": "prod"},
    flow_timeout=10.0,
)
assert r2 == {
    "run_id": "req-001",
    "flow": "billing-job",
    "env": "prod",
    "value": 105,
    "path": "/@inspect_runtime",
    "attempt": 1,
    "has_budget": True,
    "cancelled": False,
}
```

---

## 4. 重试、超时、校验与内置日志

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

> **提示**：重试耗尽和超时异常定义在 `streamlet.exceptions` 中——按需导入 `from streamlet.exceptions import FlowTimeoutError, NodeTimeoutError, RetryExhaustedError`。

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `max_attempts` | `int` | `3` | 最多尝试几次（含首次执行，`>= 1`）。全部用完后抛 `RetryExhaustedError`（`max_attempts=1` 时直接抛原异常）。 |
| `delay_seconds` | `float` | `0.1` | 第一次失败后等待的基础秒数（`>= 0`）。 |
| `backoff_factor` | `float` | `2.0` | 每次失败后等待时间的翻倍倍率（`>= 1.0`），第 `k` 次等待 `min(delay_seconds * backoff_factor**(k-1), max_delay_seconds)`。 |
| `max_delay_seconds` | `float` | `30.0` | 单次等待时间的封顶秒数（`>= 0`）。 |
| `max_total_seconds` | `float \| None` | `None` | 整个重试过程总共最多花多少秒；超预算时立刻抛 `RetryExhaustedError`（消息包含尝试次数与末次错误摘要）。 |
| `retry_on` | `tuple[type[Exception], ...]` | `(Exception,)` | 允许重试的异常类型元组（仅接受 `Exception` 子类）。注意 `OutputValidationError`、`RoutingError` 默认不重试，必须显式写进 `retry_on` 才会重试；而 `FlowDefinitionError`、`InputValidationError`、`FlowTimeoutError`、`RetryExhaustedError`、`UnexpectedAwaitableError` 绝对不会重试（写进 `retry_on` 也不生效）。 |
| `jitter` | `float` | `0.0` | 随机抖动比例（`[0.0, 1.0]`），在基准等待时间上下随机浮动 `±jitter`，防止大量请求同时重试打爆下游。 |
| `retry_if` | `Callable[[BaseException], bool] \| None` | `None` | 条件过滤谓词，作为 **`retry_on` 匹配与不可重试过滤之后的 AND 收窄条件**（如仅重试特定 HTTP 状态码）。即使返回 `True` 也不会放行绝对不可重试异常，且 `OutputValidationError` / `RoutingError` 仍须显式列入 `retry_on`；面对 `ExceptionGroup` 时要求所有叶子异常均满足。非可调用对象立即抛 `FlowDefinitionError`。 |

### 4.2 开箱 Pydantic 校验与输出自愈

- 默认运行时会自动挂载 `PydanticValidationMiddleware`，按节点函数的类型注解校验并转换数据（如把 `dict` 转成 `BaseModel`，把 `"42"` 转成 `int`）：
  - 入参不合格：抛出 `InputValidationError`（绝对不会重试）。
  - 返回值不合格：抛出 `OutputValidationError`（写进 `RetryPolicy(retry_on=(OutputValidationError,))` 即可自动重试自愈）。
- **按需关闭或清理缓存**：
  - 全局关闭：`Runtime(validate=False)`；
  - 单个节点跳过：`@node(metadata={"validate": False})`；
  - 只校验入参、不校验出参：`PydanticValidationMiddleware(validate_outputs=False)`；
  - 动态重定义类型后清空校验缓存：`streamlet.plugins.validation.clear_validation_cache()`。
- **校验边界与自定义对象容器**：运行时校验完全遵循 Pydantic v2 公开 `TypeAdapter` 契约；超出原生 `TypeAdapter` 支持范围的注解（如 `typing.Self`、含任意自定义对象字段的裸 `dataclass`/`TypedDict`，或无法解析的局部前向引用）会安全跳过校验而不中断执行；需要严格校验自定义对象容器时，请使用 `BaseModel`（配置 `model_config = ConfigDict(arbitrary_types_allowed=True)`）或为 `dataclass`/`TypedDict` 声明 `__pydantic_config__ = ConfigDict(arbitrary_types_allowed=True)`。
- **惰性迭代器边界**：懒迭代器错误转译覆盖顶层及递归嵌套的 `Iterable`/`Generator` 参数与返回值；嵌入急切容器或模型字段内部（如 `list[Iterable[int]]`、`BaseModel` 字段）的惰性迭代器遵循 Pydantic 原生行为（如需输入期校验失败拦截，建议使用具体容器如 `list[list[int]]` 或顶层 `Iterable[T]`）。

### 4.3 内置中间件速查

默认中间件列表由 `default_middlewares(before_retry=(), per_attempt=(), *, validate=True)` 生成，**默认只包含核心中间件**（`RetryMiddleware`、`PydanticValidationMiddleware`、`TimeoutMiddleware`，外加按需挂载的 `LoggingMiddleware`），**绝不默认启用** `RunTrackerMiddleware` 或 `CheckpointMiddleware`。从外到内依次为：

`(*before_retry, RetryMiddleware(), *per_attempt, [PydanticValidationMiddleware()], TimeoutMiddleware())`

| 内置组件（导入自 `streamlet.plugins` / `streamlet.runtime`） | 默认启用？ | 作用 |
|---|---|---|
| `default_middlewares(before_retry=(), per_attempt=(), *, validate=True)` | — | 构建默认中间件列表，方便把自定义或按需插件插在重试外层（`before_retry`，整节点只进出一次）或单次尝试内层（`per_attempt`，每次重试都会执行，覆盖入参校验、函数执行、超时与出参校验）。 |
| `RetryMiddleware()` | 是 | 执行节点的 `RetryPolicy`，管理重试次数、等待时间、总耗时预算与整条流程超时预算。 |
| `PydanticValidationMiddleware(*, validate_outputs=True)` | 是（`validate=True`） | 校验并转换节点的入参和出参。 |
| `TimeoutMiddleware()` | 是 | 执行单步超时（`timeout`）并触发取消信号；不会误把业务代码自己抛出的 `TimeoutError` 当成框架超时。 |
| `LoggingMiddleware(logger_name="streamlet", level=logging.INFO)` | 否（按需挂载） | 用标准库 `logging` 记录每个节点的开始、完成耗时、挂起、取消或失败日志。 |
| `RunTrackerMiddleware(store=None, *, namespace_prefix="trace", record_output=True)` | 否（按需挂载） | 基于 `StateStore`（默认 `MemoryStore`）记录每个节点的不可变状态快照 `NodeState`（`status: NodeStatus` 为 `"running"`/`"succeeded"`/`"failed"`/`"suspended"`/`"cancelled"`），提供 `get_run(run_id)` 与 `clear_run(run_id)`，绝不跳过执行。 |
| `CheckpointMiddleware(store=None, *, namespace_prefix="checkpoint", key_fn=None)` | 否（按需挂载） | 基于 `StateStore`（默认 `MemoryStore`）按 `(f"{prefix}:{run_id}", f"{node_path}:{structure_hash}")` 缓存正常返回的节点输出（支持缓存 `None`，异常/挂起/取消绝不缓存），实现同 `run_id` 断点续跑与拓扑变更自动失效，提供 `clear_run(run_id)`。 |

配套存储抽象位于 `streamlet.storage`（`StateStore` 5 方法异步协议 + `MemoryStore(max_namespaces=1000)` 线程安全 LRU 默认实现），详细用法与自定义后端接入见 **[插件开发指南](插件开发指南.md#示例-c内置按需挂载插件状态追踪runtrackermiddleware-断点续跑checkpointmiddleware与统一存储后端statestore)**。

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

# 单节点豁免校验或全局关闭校验
assert rt.run(raw_passthrough, "not-checked") == "not-checked"  # type: ignore[comparison-overlap]
assert Runtime(validate=False).run(structured_call, "300") == {"code": "invalid"}  # type: ignore[comparison-overlap]
```

---

## 5. 异常速查表

全部异常与控制流信号都定义在 `streamlet.exceptions` 中（其中最常用的 5 个：`StreamletError`、`FlowDefinitionError`、`InputValidationError`、`OutputValidationError`、`RoutingError` 也可以直接从顶层 `streamlet` 导入）。

| 异常 / 信号 | 父类 | 什么时候触发 | `\|` / `safe()` 能捕获？ | `RetryPolicy` 会重试？ |
|---|---|---|---|---|
| `StreamletError` | `Exception` | 所有 Streamlet 框架异常的公共基类（统一提供 `.node_name`、`.node_path`、`.retryable`、`.context`） | 是 | 默认否（`retryable=False`） |
| `FlowDefinitionError` | `StreamletError` | 流程定义或编译出错（参数接不上、`.output` 歧义或越界、缺少 `ExtensionHandler`、在事件循环里误调 `.run()`、有界 `Runtime` 重入等） | **否（直接穿透）** | **绝对不重试**（写进 `retry_on` 也不生效） |
| `InputValidationError` | `StreamletError` | 入参绑定或 Pydantic 入参校验失败，或 `each()` 收到字符串/字典/非可迭代输入 | 是 | **绝对不重试**（写进 `retry_on` 也不生效） |
| `OutputValidationError` | `StreamletError` | 节点返回值没通过 Pydantic 校验 | 是 | 仅当显式写进 `retry_on` 时 |
| `RoutingError` | `StreamletError` | `route()` 运行时找不到匹配分支且没设默认分支（附带 `node_path`） | 是 | 仅当显式写进 `retry_on` 时 |
| `NodeTimeoutError` | `StreamletError, TimeoutError` | 单次节点尝试超过了 `@node(timeout=...)`（附带 `node_name`、`node_path`、`timeout_seconds`） | 是 | **是（默认 `retryable=True`）** |
| `FlowTimeoutError` | `StreamletError, TimeoutError` | 整条流程超过了 `run_with(..., flow_timeout=...)`（消息与属性均包含超时节点名与 `node_path`） | **否（直接穿透）** | **绝对不重试**（写进 `retry_on` 也不生效） |
| `RetryExhaustedError` | `StreamletError` | 重试次数或 `max_total_seconds` 用完仍失败（`.last_exception` 保留末次异常，`.attempt_errors` 记录每次尝试摘要元组，Python 3.11+ 自动附带 `Attempt history:` note） | 是（且自动匹配根因异常类型） | **绝对不重试**（写进 `retry_on` 也不生效） |
| `UnexpectedAwaitableError` | `StreamletError, TypeError` | 同步 `@node` 错误地返回了协程或 awaitable 对象 | 是 | **绝对不重试**（写进 `retry_on` 也不生效） |
| `FlowControlSignal` | `BaseException` | 自定义扩展发出的非报错暂停信号（如等待人工审批） | **否（直接穿透）** | **否（直接绕过重试）** |

```python
import anyio
from streamlet import InputValidationError, Runtime, node, safe
from streamlet.exceptions import FlowTimeoutError, NodeTimeoutError


@node
def need_int(x: int) -> int:
    return x


@node(timeout=0.05)
async def slow_node() -> str:
    await anyio.sleep(0.5)
    return "never"


# 1. 入参校验失败可被 safe() 捕获，且绝不重试
bad_in = safe(need_int).run("abc")
assert not bad_in.ok and bad_in.error is not None
assert bad_in.error.matches(InputValidationError)

# 2. 单步超时可被 safe() / | 捕获
node_to = safe(slow_node).run()
assert not node_to.ok and node_to.error is not None
assert node_to.error.matches(NodeTimeoutError)

# 3. 整条流程超时会穿透 safe() 直接中止运行
try:
    Runtime().run_with(safe(slow_node), flow_timeout=0.02)
except FlowTimeoutError:
    pass
else:
    raise AssertionError("FlowTimeoutError should propagate past safe()")
```

---

## 6. 子模块速查表

除了顶层 `streamlet` 的 20 个日常符号外，进阶扩展能力按模块清晰划分（完整实战请看 **[插件开发指南](插件开发指南.md)**）：

| 模块 | 主要公开导出 | 典型用途 |
|---|---|---|
| `streamlet` | 20 个顶层日常符号（`node`、`Node`、`Flow`、`Runtime`、`RetryPolicy`、`Result`、`ErrorRecord`、`parallel`、`each`、`route`、`loop`、`safe`、`alias`、`CAUGHT_ERROR`、`current_context` 及 5 个常用异常） | 日常业务编排与运行 |
| `streamlet.flow` | `extension`（以及顶层已导出的 `Flow`、`Node`、`node`、`parallel`、`each`、`route`、`loop`、`safe`、`alias`） | 定义流程与自定义扩展节点（8 对大小写对称构建器） |
| `streamlet.nodes` | `Flow`、`Node`、`Bound`、`Sequence`、`Parallel`、`Each`、`Route`、`Loop`、`Safe`、`Catch`、`Alias`、`Extension`、`AnyNode`、`NODE_TYPES`、`OutputRef`、`EvalContext`、`RunSession`、`SavedOutputs`、`CompiledFlow`、`PipeMode`、`ResolvedRef`、`walk_nodes`、`iter_children_with_segments`、`flatten_sequence`、`structure_hash`、`default_flow_name`、`format_node_path`、`parse_node_path`、`register_hooks`（并重导出 `NodeSpec`、`RetryPolicy`、`CAUGHT_ERROR`、`ErrorSentinel`、`EMPTY_MAPPING`、`NodePath`） | 遍历统一节点树、做穷尽 `match` 分析、计算结构哈希与路径 |
| `streamlet.spec` | `NodeSpec`、`RetryPolicy`、`CAUGHT_ERROR`、`ErrorSentinel`、`EMPTY_MAPPING`、`NodePath` | 纯值节点配置规格与哨兵定义 |
| `streamlet.compiler` | `CompiledFlow`（含 `.root` 与 `.extension_kinds`）、`PipeMode`（`NONE`/`SINGLE`/`UNPACK_PARALLEL`/`DISCARD`）、`ResolvedRef`（含 `relative_path`）、`compile_flow`、`to_static_path` | 编写整图运行器或静态分析工具 |
| `streamlet.serializers` | 专门的序列化包（精确 5 导出）：`Serializer`（零继承 2 方法 `@runtime_checkable Protocol`：`dumps`/`loads`）、`CloudPickleSerializer`（默认，支持闭包/`lambda`/`@node`）、`JsonSerializer`（纯 stdlib 安全可读 UTF-8 JSON，默认拒 `NaN`），以及便捷函数 `dumps`/`loads` | 跨进程传输或持久化存储时灵活切换 `cloudpickle` 与安全 JSON 序列化 |
| `streamlet.storage` | 专门的存储包（精确 2 导出）：`StateStore`（零继承 5 方法异步 `@runtime_checkable Protocol`：`get`/`set`/`delete`/`list_items`/`clear_namespace`）、`MemoryStore`（线程安全有界 LRU 默认实现） | 为追踪、断点等有状态插件提供统一可插拔存储后端 |
| `streamlet.executors` | 专门的执行器包（精确 2 导出）：`NodeExecutor`（零继承 `@runtime_checkable Protocol`：`tags` + `execute`）、`LocalExecutor`（基于 `anyio` 的默认进程内执行器） | 编写或选用按 `tags` 路由的节点执行器（`NodeExecutor` 亦在 `streamlet.plugins` 重导出） |
| `streamlet.plugins` | 专门的插件包（精确 27 导出）：插件协议与回调（`NodeExecutor`、`Middleware`、`ExtensionHandler`、`ChildEvaluator`、`NextCall`）、`NodeCall`（含 `.node_path`）、`ExtensionContext`（含 `.node` 与 `.node_path`）、`FlowContext`、`NodeContext`（含 `.path`）、`Result`、`ErrorRecord`（含 `.node_path`）、`NO_PIPE`、`EMPTY_MAPPING`、`current_context`、`use_flow_context`、`dumps`、`loads`、`run_node_callable`、`run_node_callable_sync`，4 个核心内置中间件（`PydanticValidationMiddleware`、`TimeoutMiddleware`、`RetryMiddleware`、`LoggingMiddleware`），以及 2 个默认不加载、按需挂载的有状态插件（`RunTrackerMiddleware`、`NodeState`、`NodeStatus`、`CheckpointMiddleware`）；校验工具函数（`validate_value`、`get_type_adapter`、`clear_validation_cache`）位于 `streamlet.plugins.validation` | 编写各类插件、按需启用追踪/断点中间件与跨进程序列化 |
| `streamlet.runners` | 专门的运行器包（精确 2 导出）：`FlowRunner`（零继承 `@runtime_checkable Protocol`）、`LocalRunner`（遵循纯依赖倒置，零导入具体中间件） | 编写整图运行器或组合包装本地运行器 |
| `streamlet.runtime` | 唯一装配总入口（精确 3 导出）：`Runtime`、`current_runtime`、`default_middlewares` | 读取或管理当前活跃运行时、拼装默认核心中间件栈 |
| `streamlet.exceptions` | 全部 9 个框架异常 + `FlowControlSignal` | 精确捕获异常或编写暂停挂起类插件 |

> **5 大对称扩展包统一约定**：`Serializer`、`StateStore`、`NodeExecutor`、`Middleware`、`ExtensionHandler`、`FlowRunner` 全部为 `@runtime_checkable Protocol`（**无需继承基类**）；`Runtime`（`streamlet.runtime`）是全库唯一装配默认实现的总入口，`default_middlewares()` 严格只启用核心中间件，不默认加载 `RunTrackerMiddleware` 或 `CheckpointMiddleware`。
