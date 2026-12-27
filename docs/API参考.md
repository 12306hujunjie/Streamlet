# Streamlet API 参考手册

本手册面向日常使用 Streamlet 编写业务的开发者，按**功能维度**完整列出所有用户接口、参数含义与可直接运行的示例。

> 需要扩展自定义执行器、缓存/追踪中间件、外部编排器接入或自定义语法原语？请移步 **[插件开发指南](插件开发指南.md)**。
> 想了解底层 IR 与微内核设计？请查阅 **[核心架构设计文档](核心架构设计文档.md)**。

---

## 快速导航

| 我想做什么 | 查看章节 |
|---|---|
| 把普通函数/异步函数/类声明为节点，配置重试、超时、标签 | [1. 节点定义：`@node` 与 `Node`](#1-节点定义node-与-node) |
| 顺序串联、固定参数绑定、并行扇出、列表批量并发 | [2.1 顺序与绑定](#21-顺序串联--与参数绑定-stepkv) · [2.2 并行](#22-并行扇出-para-b-与-a-b) · [2.3 批量并发](#23-批量并发-each-与-step-) |
| 按返回值走条件分支、引用上游中间结果 | [2.4 条件路由](#24-条件路由-route-与-key-branch--default) · [2.8 命名与 `.out` 引用](#28-命名作用域引用-namedalias-step-与-out) |
| 异常兜底、批处理局部容错、循环、动态生成子流 | [2.5 异常捕获 `\|`](#25-异常捕获--与-error-占位) · [2.6 `safe()`](#26-安全隔离-safeflow-与-result--errorrecord) · [2.7 循环](#27-有界循环-loop-与固定次数-flow--n) · [2.9 动态子流](#29-动态子流节点返回-flow) |
| 配置并发上限、共享资源、超时、上下文、`with rt:` | [3. 运行、配置与上下文](#3-运行配置与上下文) |
| 细粒度控制指数退避重试、Pydantic 校验、内置日志 | [4. 重试、超时、校验与日志](#4-重试超时校验与日志内置开箱功能) |
| 查某个异常什么时候抛、能不能被捕获或重试 | [5. 异常速查表](#5-异常速查表) |
| 查扩展插件相关的子模块导入路径 | [6. 扩展与自定义插件入口](#6-扩展与自定义插件入口) |

常用核心能力（共 19 个公开符号）全部可以直接从顶层 `streamlet` 导入：

```signature
from streamlet import (
    Error, ErrorRecord, Flow, Node, OutputValidationError, Result, RetryPolicy,
    RoutingError, Runtime, StreamletError, WiringError, current_flow, each,
    loop, named, node, par, route, safe,
)
```

---

## 1. 节点定义：`@node` 与 `Node`

用 `@node` 装饰普通同步函数、`async def` 异步函数、`lambda`、闭包或实现了 `__call__`（同步或异步）的可调用对象，即可得到可编排的 `Node`：

```signature
@node
def fn(...) -> R: ...

@node(
    *,
    id: str | None = None,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryPolicy | None = None,
    timeout: float | None = None,
    void: bool = False,
    meta: Mapping[str, Any] | None = None,
)
def fn(...) -> R: ...
```

### 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `id` | `str \| None` | `"{module}.{qualname}"` | 节点唯一标识。同一流程内若两个不同节点共享相同 `id` 会报 `WiringError`（同一流程内多个 `lambda` 或同一可调用类的多个实例会生成相同默认 `id`，务必显式传入不同 `id=`）。 |
| `name` | `str \| None` | 函数名 / 类名 | 显示名，用于 Mermaid 流程图、日志和执行路径（`step_path`）。 |
| `tags` | `str \| Iterable[str] \| None` | `None` | 能力标签（如 `"gpu"`、`{"gpu", "cuda12"}`），用于把节点派发给匹配的自定义执行器。 |
| `retry` | `int \| RetryPolicy \| None` | `None` | 重试策略。传整数 `n` 等价于 `RetryPolicy(max_attempts=n)`；传 `RetryPolicy` 可细调退避、抖动与可重试异常类型。 |
| `timeout` | `float \| None` | `None` | 单次尝试超时秒数（正有限浮点数）；超时抛出 `NodeTimeoutError`。 |
| `void` | `bool` | `False` | 设为 `True` 时执行副作用函数并照常做输出校验，但清空传给下游的管道值（顶层返回 `None`）。 |
| `meta` | `Mapping[str, Any] \| None` | `None` | 附着在节点上的只读自定义元数据；内置约定 `meta={"validate": False}` 可单独关闭该节点的 Pydantic 校验。 |

### `Node` 常用属性与使用注意点

- **直接调用原函数做单测**：`step(x=1)` 是**声明式绑定参数**（返回新的 `Flow`），执行流程请用 `step.run(...)` / `await step.arun(...)`；如果要在单元测试里绕开框架直接调原始函数，调用 `step.fn(...)`。
- **常用只读属性**：`step.fn`（原始可调用对象）、`step.id`、`step.name`、`step.out`（上游输出引用）、`step.spec`（节点配置）。
- **不支持的对象**：`functools.partial`（请直接用 `step(k=v)` 绑定）、已有 `Flow`/`Node` 实例（直接组合即可，禁止重复 `@node` 包装）、非可调用对象、无可检签名内建对象（如 `int`/`range`/`getattr`）、生成器函数和异步生成器函数（装饰时立即抛 `WiringError`）。
- **多个 `lambda` 或同类可调用实例**：由于默认 `id` 取自 `"{module}.{qualname}"`，在同一流程内放入多个 `lambda` 或同一个可调用类的多个不同实例（例如 `node(id="mul2")(Multiplier(2)) >> node(id="mul3")(Multiplier(3))`）时，请务必显式传入不同的 `id=`，否则编译期会抛出 `Duplicate node id` 的 `WiringError`。

```python
import asyncio
from streamlet import RetryPolicy, node


@node(name="normalize", tags="cpu", timeout=2.0)
def normalize(text: str) -> str:
    return text.strip().upper()


@node(retry=RetryPolicy(max_attempts=2, backoff_s=0.0))
async def async_suffix(text: str, suffix: str = "!") -> str:
    await asyncio.sleep(0)
    return f"{text}{suffix}"


class Multiplier:
    def __init__(self, factor: int) -> None:
        self.factor = factor

    def __call__(self, x: int) -> int:
        return x * self.factor


times3 = node(name="times3")(Multiplier(3))

# 1. 通过 .fn 直接测试原始 Python 函数
assert normalize.fn("  hi ") == "HI"
assert times3.fn(4) == 12

# 2. 通过流程运行（同步 / 异步节点自动混排）
assert (normalize >> async_suffix(suffix="?")).run("  ok ") == "OK?"
assert times3.run(5) == 15
```

---

## 2. 流程编排全集

所有编排表达式都会产出不可变的 `Flow` 对象，支持任意嵌套组合，并在执行前或调用 `.compile()` 时完成静态接线检查。

### 2.1 顺序串联 `>>` 与参数绑定 `step(k=v)`

- `a >> b >> c`：将上一步的返回值作为位置参数传给下一步。
- `step(*args, **kwargs)`：声明式预绑定部分参数，剩余未绑定的位置参数由上游输出填充。
- 若下游节点不接收位置参数（如 0 参函数，或位置参数已被全部绑定），上游值会被自动丢弃，下游照常执行。
- 若上游节点标记了 `@node(void=True)`，其返回值不会传入下游（下游使用自身默认参数或绑定参数）。

> **注意（位置绑参顺序遵循 `functools.partial`）**：当上游非空管道传入多参非对称节点（例如 `def sub(a: int, b: int) -> int: return a - b`）时，位置绑参 `ten >> sub(3)` 按 `functools.partial(sub, 3)(10)` 顺序计算，得到 `sub(3, 10) == -7`（绑定的位置参数在前，上游管道值追加在后）。推荐优先使用关键字绑参 `ten >> sub(b=3)`（计算 `sub(10, 3) == 7`），避免参数顺序误解。

```python
from streamlet import node

audit_log: list[str] = []


@node(void=True)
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

# 位置绑参与 functools.partial 一致；推荐优先使用关键字绑参
assert (ten >> sub(3)).run() == -7
assert (ten >> sub(b=3)).run() == 7
```

### 2.2 并行扇出 `par(a, b)` 与 `[a, b]`

- `[a, b]` 与 `par(a, b)` 都会把同一份上游输出（或入口参数）并发广播给每个分支，返回分支结果组成的 `tuple`。
- **自动解包规则（严格保护可选默认参数）**：
  - 仅当下游**必填**位置参数个数精确等于并行分支数（`min_pos == arity`，例如 `def merge(a, b, tag="ok")` 接 2 路 `Par`），或下游为纯 `*args`（无自由命名位置参数且含 `*args`，如 `def collect(*items)`）时，自动解包调用 `downstream(res_a, res_b)`；**绝不借用下游带默认值的可选位置参数位凑数**；
  - 否则若下游允许接收 1 个位置参数（例如 `def summarize(pair, title="default")` 或 `def f(a, *rest)`），则把整个元组 `(res_a, res_b)` 作为单个参数传入，完整保留可选默认参数不被覆盖；
  - 否则若下游不接收任何位置参数，则丢弃上游值；其余不匹配场景在编译期抛出 `WiringError`。
- `par(a, b)` 本身就是 `Flow`，适合直接作为入口执行、绑定参数 `par(a, b)(k=v)` 或配合 `|` 做兜底；`[a, b]` 是语法糖，适合放在 `>>` 管道中间。
- **选用建议**：需要完整静态类型推断或独立配置（如入口绑参、步骤级 `concurrency`、`default=`、独立运行）时优先使用 `par()` / `each()` / `route()`；简单内联管道可使用 `[...]` / `>> {...}` 简写，且路由字典 `{...}` 仅支持放在 `>>` 右侧。

```python
from streamlet import node, par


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


# 必填元数精确匹配（min_pos == 2）：自动解包并保留可选默认值 bias=0
assert (par(double, square) >> add_two).run(3) == 15

# 可选参数不凑数（min_pos == 1）：整体接收元组，保留 title="default"
assert (par(double, square) >> summarize).run(3) == "default:6+9"

# 纯 *args（无自由命名位置参数）：自动解包任意分支数
assert (par(double, square) >> collect).run(3) == [6, 9]

# 终端并行：直接返回 tuple
assert par(double, square).run(3) == (6, 9)
```

### 2.3 批量并发 `each()` 与 `[step, ...]`

```signature
def each(
    body: Flow[OutT] | list[Any],
    *,
    concurrency: int | None = None,
) -> Flow[list[OutT]]: ...
```

- `each(step, concurrency=N)` 是强类型一等组合子（返回 `Flow[list[OutT]]`），支持独立 `.run()`/`.arun()`、`>>`/`|`/`safe()`/`named()` 组合，并可直接指定步骤级并发上限 `concurrency`（非正整数时立即抛出 `WiringError`）；`[step, ...]` 是等价的无并发参数简写语法糖。
- 接收上游或入口的任意可迭代对象，对每个元素并发执行 `step`，按原顺序返回 `list`；空列表直接返回 `[]`。
- **防误用保护（运行期可隔离）**：为防止把字符串拆成单字符或把字典拆成键列表，运行期收到 `None`、非可迭代对象、`str`、`bytes`、`bytearray` 或 `Mapping`（如 `dict`）时抛出 **`InputValidationError`**（硬不可重试，但可被 `safe()` 与 `Catch` 捕获隔离）。
- **并发限流**：未指定步骤级 `concurrency` 时遵循 `Runtime(concurrency=N)` 上限。

```python
from streamlet import Runtime, each, node, safe
from streamlet.exceptions import InputValidationError


@node
def split_numbers(text: str) -> list[int]:
    return [int(part) for part in text.split(",") if part]


@node
def triple(n: int) -> int:
    return n * 3


@node
def return_str(text: str) -> str:
    return text


# 一等组合子：步骤级并发限流 + 强类型 Flow[list[int]]
batch = split_numbers >> each(triple, concurrency=2)
assert batch.run("1,2,3,4") == [3, 6, 9, 12]
assert each(triple, concurrency=2).run([2, 5]) == [6, 15]

# 简写语法糖 [step, ...] 配合 Runtime(concurrency=...)
assert Runtime(concurrency=2).run(split_numbers >> [triple, ...], "") == []

# 运行期非法可迭代输入抛出 InputValidationError，可被 safe() 或 Catch 隔离
bad = safe(return_str >> each(triple)).run("abc")
assert not bad.ok and bad.error is not None
assert bad.error.matches(InputValidationError)
```

### 2.4 条件路由 `route()` 与 `{key: branch, ...: default}`

```signature
def route(
    branches: Mapping[Any, Flow[OutT]],
    *,
    default: Flow[_AltT] | None = None,
) -> Flow[OutT | _AltT]: ...
```

- `route({k1: b1, k2: b2}, default=default_branch)` 是强类型一等组合子（返回 `Flow[OutT]`），支持独立 `.run()`/`.arun()` 及任意组合；`upstream >> {k1: b1, k2: b2, ...: default_branch}` 是等价的字典简写语法糖（注意 `{...}` 仅支持放在 `>>` 右侧，不能直接作为管道左侧起点）。
- **精确键匹配**：严格区分 `bool` 与 `int`（`True` 不会误命中 `1`，`False` 不会误命中 `0`），支持 `None` 作为键。
- **默认分支**：可在 `route()` 中通过 `default=` 参数或在字典中用 `...` 指定默认分支，但不可同时指定二者（否则抛出 `WiringError`）。
- **未命中行为（运行期可隔离）**：若没有默认分支且运行期键未命中任何分支，抛出 **`RoutingError`**（携带 `step_path`；默认不可重试，但可被 `safe()` 与 `Catch` 捕获，也可通过 `RetryPolicy(retry_on=(RoutingError,))` 显式允许重试）。
- 路由键本身会被路由节点消费，分支节点不会自动收到该路由键；若分支需要上游业务数据，请配合 `named()` + `.out` 显式传入。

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
# 严格区分 bool 与 int：True 不会误命中 1，而是落入默认分支
assert router.run(True) == "other"
assert router.run(None) == "is-none"
assert router.run("x") == "other"

# 无默认分支未命中时抛出 RoutingError，可被 safe() / Catch 正常隔离
strict_router = identity >> route({"vip": hit(label="VIP")})
miss = safe(strict_router).run("guest")
assert not miss.ok and miss.error is not None
assert miss.error.matches(RoutingError)
```

### 2.5 异常捕获 `|` 与 `Error` 占位

- `primary | fallback`：当 `primary` 抛出任意可捕获业务异常时，运行 `fallback` 兜底。
- `primary | {ExcA: handler_a, (ExcB, ExcC): handler_b, ...: default}`：按异常类型或异常元组精确分派，`...` 作为兜底分支。
- **链式回退**：`a | {ValueError: b} | c` 会先由内层 `|` 匹配 `ValueError`，未匹配的异常或 `b` 自身抛出的异常会继续交由外层 `c` 兜底。
- **自动穿透重试包装**：若节点配置了 `retry` 并最终抛出 `RetryExhaustedError`，`Catch` 既能匹配 `RetryExhaustedError`，也能直接匹配其根因异常类型（如 `ConnectionError`）。
- **注入错误详情**：在兜底分支的参数绑定中传入 `Error` 哨兵（如 `recover(err=Error)`），运行时会自动替换为 `ErrorRecord` 对象；兜底分支同时保留 `primary` 原本的入参/上游管道值。`Error` 必须作为直接参数传入，不支持嵌套在 `list`/`dict`/`tuple` 等容器内（否则构造期立即抛 `WiringError`）。

```python
from streamlet import Error, ErrorRecord, RetryPolicy, node


@node(retry=RetryPolicy(max_attempts=2, backoff_s=0.0, retry_on=(ConnectionError,)))
def fetch_remote(key: str) -> str:
    if key == "net":
        raise ConnectionError("unreachable")
    if key == "bad":
        raise ValueError("invalid key")
    return f"data:{key}"


@node
def use_cache(key: str, err: ErrorRecord) -> str:
    # 即使 fetch_remote 重试耗尽变为 RetryExhaustedError，仍能命中 ConnectionError 分支
    return f"cached:{key}:retry_exhausted={'RetryExhaustedError' in err.type_name}"


@node
def handle_bad(key: str, err: ErrorRecord) -> str:
    return f"bad:{key}:{err.message}"


@node
def final_default(key: str) -> str:
    return f"default:{key}"


resilient = (
    fetch_remote
    | {
        ConnectionError: use_cache(err=Error),
        (ValueError, KeyError): handle_bad(err=Error),
    }
    | final_default
)

assert resilient.run("net") == "cached:net:retry_exhausted=True"
assert resilient.run("bad") == "bad:bad:invalid key"
assert resilient.run("ok") == "data:ok"
```

### 2.6 安全隔离 `safe(flow)` 与 `Result` / `ErrorRecord`

`safe(target)` 把任意流程包装成永不因业务异常中断的 `Flow[Result[T]]`，非常适合与批量并发 `[safe(step), ...]` 搭配使用。

**`Result[T]` 成员**：

| 成员 | 类型 / 签名 | 说明 |
|---|---|---|
| `.ok` | `bool` | 成功为 `True`，失败为 `False`。 |
| `.value` | `T \| None` | 成功时的返回值；失败时为 `None`。 |
| `.error` | `ErrorRecord \| None` | 失败时的异常快照；成功时为 `None`。 |
| `.unwrap()` | `() -> T` | 成功时返回 `.value`；失败时抛出 `StreamletError`。 |

**`ErrorRecord` 成员**：

| 成员 | 类型 / 签名 | 说明 |
|---|---|---|
| `.type_name` | `str` | 异常全限定类名（如 `"builtins.ValueError"`）。 |
| `.type_mro` | `tuple[str, ...]` | 异常继承链全限定名元组。 |
| `.message` | `str` | 异常消息文本。 |
| `.retryable` | `bool` | 是否可重试标记。 |
| `.cause` | `ErrorRecord \| None` | 原始根因异常快照（如有）。 |
| `.node_name` | `str \| None` | 触发该异常的节点名（若异常附带 `node_name`）。 |
| `.step_path` | `str \| None` | 触发该异常的规范路径（如 `RoutingError` 或 `FlowControlSignal` 附带的 `step_path`）。 |
| `.sub_errors` | `tuple[ErrorRecord, ...]` | 当原异常为 `ExceptionGroup` / `BaseExceptionGroup` 时展开的所有叶子异常快照元组；普通异常为空元组 `()`。 |
| `.matches(*exc_types)` | `(*type[BaseException]) -> bool` | 判断该异常自身或其父类（`type_mro`）是否匹配给定异常类型；若 `.sub_errors` 非空，当所有子异常均匹配给定异常类型时也返回 `True`。 |

```python
from streamlet import Result, node, safe


@node
def divide_100(n: int) -> float:
    return 100 / n


ok_res: Result[float] = safe(divide_100).run(4)
err_res: Result[float] = safe(divide_100).run(0)

assert ok_res.ok and ok_res.unwrap() == 25.0
assert not err_res.ok
assert err_res.error is not None
assert err_res.error.matches(ZeroDivisionError, ArithmeticError)
```

### 2.7 有界循环 `loop()` 与固定次数 `flow * n`

```signature
def loop(
    body: Flow[OutT] | list,
    *,
    until: Callable[[OutT], Any] | None = None,
    max_steps: int = 100,
) -> Flow[OutT]: ...
```

- 采用 do-while 语义：**至少执行 1 轮**，每轮输出作为下一轮输入，最多执行 `max_steps` 轮。
- `until` 接收每轮输出，支持**同步函数**和 **`async def` 异步函数**，返回真值即停止并返回该轮输出。
- `flow * n`（或 `n * flow`）是固定重复 `n` 次的简写（`n >= 1`，等价于 `loop(flow, max_steps=n)`）。

```python
import asyncio
from streamlet import loop, node


@node
def double(x: int) -> int:
    return x * 2


async def reached_target(val: int) -> bool:
    await asyncio.sleep(0)
    return val >= 32


# 固定重复 3 次：2 -> 4 -> 8 -> 16
assert (double * 3).run(2) == 16

# 同步 until 谓词
assert loop(double, until=lambda v: v >= 20, max_steps=10).run(3) == 24

# 异步 until 谓词
assert asyncio.run(loop(double, until=reached_target, max_steps=10).arun(1)) == 32
```

### 2.8 命名作用域引用 `named("alias", step)` 与 `.out`

- 在顺序流程中，任意上游步骤都可以通过 `step.out` 在下游参数绑定中引用其输出，例如 `downstream(orig=step.out)`。`.out` 必须作为直接参数传入，不支持嵌套在 `list`/`dict`/`tuple` 等容器内（否则构造期立即抛 `WiringError`）。
- **同名消歧**：如果同一个 `@node` 在流程里出现了两次，直接写 `step.out` 会因指向不明确而在编译期抛出 `WiringError`。用 `named("alias", step)` 分别命名即可消歧。
- **作用域安全**：引用未出现在当前流程、或不在当前可见词法作用域（例如兄弟路由分支）中的 `.out`，都会在 `.compile()` / 执行前报 `WiringError`。

```python
from streamlet import WiringError, named, node


@node
def add_one(x: int) -> int:
    return x + 1


@node
def combine(latest: int, first: int, second: int) -> tuple[int, int, int]:
    return (first, second, latest)


# 同一个 add_one 复用两次，用 named() 区分各自产出
s1 = named("first", add_one)
s2 = named("second", add_one)
flow = s1 >> s2 >> add_one >> combine(first=s1.out, second=s2.out)
assert flow.run(10) == (11, 12, 13)

# 未消歧的重复引用会在编译期立即报错
try:
    (add_one >> add_one >> combine(first=add_one.out, second=add_one.out)).compile()
except WiringError as exc:
    assert "Ambiguous .out" in str(exc)
```

### 2.9 动态子流（节点返回 `Flow`）

任何同步或异步 `@node` 都可以直接返回一个新组装的 `Flow`（例如 Agent 根据模型输出动态决定后续要调哪些工具）。运行时会自动编译并内联执行该子流，将其结果作为该节点的最终输出（最大嵌套深度 64 层）。

> **提示**：动态子流以空入口参数启动，请使用 `step(arg=...)` 把动态数据绑定到返回的子流上。在追踪与中间件视角下，工厂节点产出 `Flow` 即完成该节点自身生命周期，随后运行器在 `/<node>/$sub/...` 路径下执行子流，并向子流节点透传由父流与子流确定性派生的组合 `topology_digest`。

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

### 3.1 `Flow` 执行与导出方法

| 方法 | 说明 |
|---|---|
| `flow.run(*args, **kwargs)` | 使用当前活跃的 `Runtime` 同步运行流程（不能在已有事件循环线程内调用）。 |
| `await flow.arun(*args, **kwargs)` | 使用当前活跃的 `Runtime` 异步运行流程。 |
| `flow.compile()` | 提前执行静态接线校验并返回不可变的 `CompiledFlow`（可缓存复用，避免重复编译）。 |
| `flow.to_mermaid(*, direction="LR")` | 生成 Mermaid 流程图文本，`direction` 为仅关键字参数，支持 `"LR"`、`"RL"`、`"TB"`、`"TD"`、`"BT"`。 |

### 3.2 `Runtime` 全部构造参数与方法

`Runtime` 是**完全不可变**的运行时配置对象，可安全跨协程/线程共享。

```signature
class Runtime:
    def __init__(
        self,
        runner: FlowRunner | None = None,
        *,
        concurrency: int | None = None,
        resources: Mapping[str, Any] | None = None,
        validate: bool | None = None,
        middlewares: Sequence[Middleware] | None = None,
        executors: Sequence[Executor] = (),
        default_executor: Executor | None = None,
        strict_tags: bool = False,
        extensions: Mapping[str, ExtensionHandler] | None = None,
    ) -> None: ...
```

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `concurrency` | `int \| None` | `None` | 单次运行内的最大并发上限（同时作用于并行分支、批量映射和叶子节点执行）；`None` 表示不限流。 |
| `resources` | `Mapping[str, Any] \| None` | `None` | 进程内本地依赖注入资源字典（如数据库连接池、锁、API 客户端），在本地节点内通过 `current_flow().resource(key)` 读取。跨进程序列化 `NodeCall` 时会默认剥离为 `EMPTY_MAP`，远端 Worker 按需由远端执行器自行注入本地资源。 |
| `validate` | `bool \| None` | `None`（等价 `True`） | 是否启用默认的 Pydantic 输入/输出类型校验；不能与 `middlewares` 或自定义 `runner` 同时显式传入（否则抛 `WiringError`）。 |
| `middlewares` | `Sequence[Middleware] \| None` | `None` | 完全自定义中间件栈（从外到内执行）；传 `()` 可清空全部中间件；推荐用 `default_middlewares(outer=..., attempt=...)` 在默认栈基础上增删。 |
| `executors` | `Sequence[Executor]` | `()` | 按 `@node(tags=...)` 路由的扩展执行器列表（详见[插件开发指南](插件开发指南.md)）。 |
| `default_executor` | `Executor \| None` | `LocalExecutor()` | 无标签节点或未命中特定执行器时的兜底执行器。 |
| `strict_tags` | `bool` | `False` | 设为 `True` 时，带 `tags` 的节点若找不到匹配的 `Executor` 立即抛 `WiringError`，不回退到 `default_executor`。 |
| `extensions` | `Mapping[str, ExtensionHandler] \| None` | `None` | 自定义 `ext(kind, ...)` 扩展原语的解释器映射。 |
| `runner` | `FlowRunner \| None` | `None` | 接管整图执行的自定义运行器（不能与上述本地选项同时传入）。 |

### 3.3 `with rt:`、`rt.with_(...)` 与 `execute()` / `aexecute()`

- **`with rt:`**：在 `with` 代码块内将 `rt` 设为当前默认运行时，代码块内直接调 `flow.run()` / `await flow.arun()` 即使用 `rt`（支持嵌套切换）。
- **`rt.with_(...)`**：基于已有 `Runtime` 不可变派生新实例，只覆盖指定选项（不能在同一次 `with_()` 中同时传 `middlewares` 和 `validate`）。其中 `with_(default_executor=None)` 会恢复为默认 `LocalExecutor()`；`with_(validate=False/True)` 会精准移除或按默认顺序插入 `PydanticValidationMiddleware`，保留当前已配置的自定义中间件。
- **`rt.run(flow, *args, **kwargs)` / `await rt.arun(...)`**：最简洁的运行入口，所有参数全部透传给业务流程，不会与框架选项重名冲突。
- **`rt.execute(flow, args=(), kwargs=None, *, run_id=None, flow_name=None, metadata=None, flow_timeout=None)`**（及异步版 **`aexecute()`**）：需要指定 `run_id`、`flow_name`、业务 `metadata` 或整条流的 `flow_timeout` 时使用。

### 3.4 运行期上下文 `current_flow()`

在任意运行中的 `@node` 内部调用 `current_flow()` 可读取只读的 `FlowContext`（在 `@node` 外部调用抛出 `LookupError`）：

| 属性 / 方法 | 返回类型 | 说明 |
|---|---|---|
| `ctx.run_id` | `str` | 当前运行的唯一 ID（未显式传入时自动生成 UUID hex）。 |
| `ctx.name` | `str` | 当前流程名称（可通过 `execute(..., flow_name=...)` 指定）。 |
| `ctx.metadata` | `Mapping[str, Any]` | 本次运行传入的只读元数据字典（顶层与嵌套字典只读，但列表等嵌套可变值不会深拷贝，并行节点间请勿原地修改）。 |
| `ctx.resource(key)` | `Any` | 读取 `Runtime(resources=...)` 中注册的资源，不存在抛 `KeyError`。 |
| `ctx.node.path` | `str` | 当前节点在流程中的规范路径（如 `"/s0/@fetch"`）。 |
| `ctx.node.attempt` | `int` | 当前是第几次尝试（从 `1` 开始计数）。 |
| `ctx.node.remaining_timeout()` | `float \| None` | 当前尝试的剩余超时秒数；无超时限制时为 `None`。 |
| `ctx.node.is_cancelled()` | `bool` | 是否已收到取消或超时信号（适合同步长任务主动轮询优雅退出）。 |

```python
from streamlet import Runtime, current_flow, node


@node(timeout=5.0)
def inspect_runtime(x: int) -> dict[str, object]:
    ctx = current_flow()
    rem = ctx.node.remaining_timeout()
    return {
        "run_id": ctx.run_id,
        "flow": ctx.name,
        "env": ctx.metadata.get("env"),
        "value": x + ctx.resource("offset"),
        "path": ctx.node.path,
        "attempt": ctx.node.attempt,
        "has_budget": rem is not None and rem > 0,
        "cancelled": ctx.node.is_cancelled(),
    }


base_rt = Runtime(resources={"offset": 10})
prod_rt = base_rt.with_(resources={"offset": 100})

# 1. with rt: 上下文切换
with base_rt:
    r1 = inspect_runtime.run(5)
    assert r1["value"] == 15

# 2. execute() 指定 run_id / flow_name / metadata / flow_timeout
r2 = prod_rt.execute(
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

## 4. 重试、超时、校验与日志（内置开箱功能）

### 4.1 `RetryPolicy` 全部参数

```signature
@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_attempts: int = 3
    backoff_s: float = 0.1
    backoff_factor: float = 2.0
    max_backoff_s: float = 30.0
    max_duration_s: float | None = None
    retry_on: tuple[type[Exception], ...] = (Exception,)
    jitter: float = 0.0
```

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `max_attempts` | `int` | `3` | 最大总尝试次数（含首次执行，`>= 1`）。耗尽后抛出 `RetryExhaustedError`（`max_attempts=1` 时直接抛出原异常）。 |
| `backoff_s` | `float` | `0.1` | 首次失败后的基础等待秒数（`>= 0`）。 |
| `backoff_factor` | `float` | `2.0` | 指数退避倍率（`>= 1.0`），第 `k` 次失败等待 `min(backoff_s * backoff_factor**(k-1), max_backoff_s)`。 |
| `max_backoff_s` | `float` | `30.0` | 单次退避等待上限秒数（`>= 0`）。 |
| `max_duration_s` | `float \| None` | `None` | 整个重试过程允许消耗的总时长上限秒数；超过后立即抛 `RetryExhaustedError`。 |
| `retry_on` | `tuple[type[Exception], ...]` | `(Exception,)` | 允许重试的异常类型元组（仅接受 `Exception` 子类）。注意非硬禁用的框架异常（如 `OutputValidationError`、`RoutingError`）需**显式写入**此元组才会重试；而硬不可重试异常（`WiringError`、`InputValidationError`、`FlowTimeoutError`、`RetryExhaustedError`、`SyncAwaitableError`）即使写入 `retry_on` 也绝不重试。 |
| `jitter` | `float` | `0.0` | 随机抖动比例（`[0.0, 1.0]`），在基准延迟上下浮动 `±jitter`，缓解并发雪崩。 |

### 4.2 开箱 Pydantic 校验与输出自愈

- 默认运行时自动挂载 `PydanticValidationMiddleware`，根据节点函数的参数与返回类型注解自动完成类型转换（如 `dict -> BaseModel`、`"42" -> int`）与严格校验：
  - 入参不合法：抛出 `InputValidationError`（**绝不重试**）。
  - 返回值不合法：抛出 `OutputValidationError`（在 `RetryPolicy(retry_on=(OutputValidationError,))` 中显式声明时自动触发**输出自愈重试**）。
- **按需关闭校验**：
  - 全局关闭：`Runtime(validate=False)`；
  - 单节点豁免：`@node(meta={"validate": False})`；
  - 仅校验入参不校验出参：`PydanticValidationMiddleware(validate_outputs=False)`。

### 4.3 内置中间件速查

默认中间件执行顺序由 `default_middlewares(outer=(), attempt=(), *, validate=True)` 构建，从外到内依次为：

`(*outer, RetryMiddleware(), *attempt, [PydanticValidationMiddleware()], TimeoutMiddleware())`

| 内置组件（导入自 `streamlet.local` / `streamlet.validation`） | 作用 |
|---|---|
| `default_middlewares(outer=(), attempt=(), *, validate=True)` | 构建默认中间件栈，可方便地往重试环外层（`outer`）或单次尝试内层（`attempt`）插入自定义中间件；`attempt` 层包裹完整的单次入参校验、执行、超时与出参校验。 |
| `RetryMiddleware()` | 执行节点 `RetryPolicy`，管理重试次数、指数退避、总时长和 `flow_timeout` 预算。 |
| `PydanticValidationMiddleware(*, validate_outputs=True)` | 校验并转换节点入参/出参（仅关键字参数）。 |
| `TimeoutMiddleware()` | 执行单次尝试超时（`timeout`）并协作设置取消信号；不吞没业务代码自己抛出的 `TimeoutError`。 |
| `LoggingMiddleware(logger_name="streamlet", level=logging.INFO)` | 用标准库 `logging` 记录每个节点的开始、完成耗时、挂起、取消或失败日志（放进 `outer` 记录整节点生命周期，放进 `attempt` 可观测含校验失败在内的每次尝试）。 |

```python
import logging
from pydantic import BaseModel

from streamlet import OutputValidationError, RetryPolicy, Runtime, node
from streamlet.local import LoggingMiddleware, default_middlewares


class Answer(BaseModel):
    code: int


tries = 0


@node(
    retry=RetryPolicy(max_attempts=3, backoff_s=0.0, retry_on=(OutputValidationError,)),
    timeout=2.0,
)
def structured_call(raw: str) -> Answer:
    global tries
    tries += 1
    if tries == 1:
        return {"code": "invalid"}  # type: ignore[return-value]
    return {"code": raw}  # type: ignore[return-value]


@node(meta={"validate": False})
def raw_passthrough(x: int) -> int:
    return x


rt = Runtime(middlewares=default_middlewares(outer=[LoggingMiddleware(level=logging.DEBUG)]))
ans = rt.run(structured_call, "200")
assert isinstance(ans, Answer) and ans.code == 200 and tries == 2

# 单节点豁免校验或全局关闭校验
assert rt.run(raw_passthrough, "not-checked") == "not-checked"  # type: ignore[comparison-overlap]
assert Runtime(validate=False).run(structured_call, "300") == {"code": "300"}  # type: ignore[comparison-overlap]
```

---

## 5. 异常速查表

框架异常与控制流信号位于 `streamlet.exceptions`（其中 `StreamletError`、`WiringError`、`OutputValidationError` 与 `RoutingError` 亦可在顶层 `streamlet` 直接导入）。

| 异常 / 信号 | 父类 | 何时触发 | `Catch` (`\|`) / `safe()` 捕获？ | `RetryPolicy` 重试？ |
|---|---|---|---|---|
| `StreamletError` | `Exception` | 所有框架异常的公共基类 | 是 | 默认否（`retryable=False`） |
| `WiringError` | `StreamletError` | 静态编译接线错误、`.out` 歧义/越界、缺失 `ExtensionHandler`、有界 `Runtime` 重入、事件循环内误调 `.run()` 等 | **否（直接穿透）** | **否（硬不可重试）** |
| `RoutingError` | `StreamletError` | 运行期动态路由键未命中任何分支且无默认分支（携带 `step_path`） | 是 | 仅当显式写入 `retry_on` 时 |
| `InputValidationError` | `StreamletError` | 节点入参绑定/Pydantic 入参校验失败，或 `Map`/`each()` 运行期收到非有效可迭代对象（如 `None`/`int`/`str`/`bytes`/`Mapping`） | 是 | **否（硬不可重试）** |
| `OutputValidationError` | `StreamletError` | 节点返回值 Pydantic 校验失败 | 是 | 仅当显式写入 `retry_on` 时 |
| `NodeTimeoutError` | `StreamletError, TimeoutError` | 单次节点尝试超出 `@node(timeout=...)` | 是 | **是（默认 `retryable=True`）** |
| `FlowTimeoutError` | `StreamletError, TimeoutError` | 整条流超出 `execute(..., flow_timeout=...)` | **否（直接穿透）** | **否（硬不可重试）** |
| `RetryExhaustedError` | `StreamletError` | 节点耗尽 `max_attempts` 或 `max_duration_s`（`.last_exception` 保留末次异常） | 是（且自动匹配根因类型） | **否（硬不可重试）** |
| `SyncAwaitableError` | `StreamletError, TypeError` | 同步 `@node` 错误地返回了协程/awaitable 对象 | 是 | **否（硬不可重试）** |
| `FlowControlSignal` | `BaseException` | 自定义扩展发出的非故障控制流信号（如人工审批暂停挂起） | **否（直接穿透）** | **否（绕过重试环）** |

```python
import anyio
from streamlet import Runtime, node, safe
from streamlet.exceptions import FlowTimeoutError, InputValidationError, NodeTimeoutError


@node
def need_int(x: int) -> int:
    return x


@node(timeout=0.05)
async def slow_node() -> str:
    await anyio.sleep(0.5)
    return "never"


# 1. 入参校验失败会被 safe() 捕获，而不会被重试
bad_in = safe(need_int).run("abc")
assert not bad_in.ok and bad_in.error is not None
assert bad_in.error.matches(InputValidationError)

# 2. 单节点超时可以被 safe() / Catch 捕获
node_to = safe(slow_node).run()
assert not node_to.ok and node_to.error is not None
assert node_to.error.matches(NodeTimeoutError)

# 3. 整流超时 FlowTimeoutError 会穿透 safe() 直接中止运行
try:
    Runtime().execute(safe(slow_node), flow_timeout=0.02)
except FlowTimeoutError:
    pass
else:
    raise AssertionError("FlowTimeoutError should propagate past safe()")
```

---

## 6. 扩展与自定义插件入口

如果你需要编写追踪/缓存中间件、多进程/GPU 执行器、外部编排器适配、自定义导出器或扩展语法原语，请按需从以下进阶模块导入，并参考 **[插件开发指南](插件开发指南.md)** 中的完整实战示例：

| 模块 | 主要公开导出 | 典型用途 |
|---|---|---|
| `streamlet.spi` | `Middleware`、`Executor`、`FlowRunner`、`FlowCompiler`、`ExtensionHandler`、`NextCall`、`ChildEvaluator`、`NodeCall`（含 `remaining_timeout()` / `is_cancelled()`）、`ExtensionContext`（含 `remaining_timeout()` / `is_cancelled()`）、`FlowContext`、`NodeContext`、`Result`、`ErrorRecord`、`NO_PIPE`、`current_flow`、`run_node_callable`、`run_node_callable_sync`、`dumps`、`loads`、`use_flow_context` | 编写各类插件与跨进程序列化 |
| `streamlet.local` | `LocalRunner`、`LocalExecutor`、`default_middlewares`、`RetryMiddleware`、`TimeoutMiddleware`、`LoggingMiddleware`（共 6 项） | 定制本地运行器、编排中间件栈 |
| `streamlet.validation` | `PydanticValidationMiddleware`、`validate_value`、`get_type_adapter`、`clear_adapter_cache` | 定制校验开关或复用 Pydantic 校验器 |
| `streamlet.dsl` | `ext`（以及顶层已导出的 `node`、`Flow`、`Node`、`par`、`each`、`route`、`named`、`safe`、`loop`） | 构造自定义扩展原语 |
| `streamlet.compiler` | `CompiledFlow`、`PipeMode`、`ResolvedRef`、`compile_flow`、`to_static_path` | 编写整图运行器或静态编译导出器 |
| `streamlet.ir` | `EMPTY_MAP`、`freeze_mapping`、`Expr`（11 种 IR 节点：`NodeExpr`/`Bind`/`Seq`/`Par`/`Map`/`Route`/`Catch`/`Safe`/`Loop`/`Named`/`ExtExpr`）、`NodeSpec`、`RetryPolicy`、`OutputRef`、`Error`、`ErrorSentinel`、`StepPath`、`format_step_path`、`parse_step_path`、`iter_children_with_segments`、`walk_expr`、`topology_digest`、`extract_subflow_expr`、`default_flow_name`（共 27 项） | 遍历流程语法树、计算拓扑指纹与规范路径 |
| `streamlet.mermaid` | `MermaidCompiler`、`MermaidDirection`、`render_mermaid` | 复用或参考内置 Mermaid 导出器 |
| `streamlet.runtime` | `Runtime`、`current_runtime` | 读取或管理当前上下文运行时 |
| `streamlet.exceptions` | 全部 9 个框架异常 + `FlowControlSignal` | 精确捕获异常或编写挂起控制流插件 |
