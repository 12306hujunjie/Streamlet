# Streamlet v3 API 参考

> 本文档覆盖 Streamlet v3 顶层 **15** 个公开符号及全部子模块（`dsl`、`runtime`、`ir`、`compiler`、`spi`、`validation`、`local`、`mermaid`、`exceptions`）的精确签名、行为契约与可运行示例。所有 ```` ```python ```` 代码块均由 `tests/test_docs_examples.py` 自动执行验证。

---

## 1. 顶层公开导出（`streamlet` — 严格 15 个符号）

```signature
from streamlet import (
    Error,           # Catch 兜底中的 ErrorRecord 注入哨兵
    ErrorRecord,     # 不可变、可序列化的异常快照（含 MRO 与 cause 链）
    Flow,            # 不可变声明式工作流容器 Flow[OutT]
    Node,            # 叶子工作流节点 Node[P, R]（继承 Flow[R]）
    Result,          # safe() 产出的不可变成功/失败结果 Result[T]
    RetryPolicy,     # 声明式指数退避重试策略
    Runtime,         # 极薄不可变执行运行时（托管 FlowRunner 或默认 LocalRunner）
    StreamletError,  # 框架异常基类
    WiringError,     # 静态编译、绑定、作用域或路由接线错误
    current_flow,    # 获取当前执行节点的只读 FlowContext
    loop,            # 有界循环组合器
    named,           # 词法别名组合器（用于 .out 消歧）
    node,            # @node 装饰器
    par,             # 静态并行扇出组合器
    safe,            # 故障隔离组合器
)
```

---

## 2. 声明式 DSL（`streamlet.dsl`）

### 2.1 `@node` 与 `Node[P, R]`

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

- 支持同步函数、异步 `async def` 函数、闭包、`lambda` 以及实现同步/异步 `__call__` 的可调用对象；拒绝 `functools.partial`、非可调用对象及（异步）生成器（抛 `WiringError`）。
- `Node` 属性：`.spec: NodeSpec`、`.fn`、`.id: str`、`.name: str`、`.expr: NodeExpr`、`.out: OutputRef`。
- `void=True`：执行函数并允许中间件（如校验中间件）校验返回，随后清空下游管道（顶层归约为 `None`，不覆写下游带默认值的参数，下游 `ExtExpr` 看到 `has_pipe=False`）。

### 2.2 `Flow[OutT]` 运算符与方法

```signature
class Flow(Generic[OutT_co]):
    @property
    def expr(self) -> Expr: ...
    @property
    def out(self) -> OutputRef: ...
    def __rshift__(self, other: Flow | list | Mapping) -> Flow: ...    # a >> b / a >> [b, c] / a >> {k: b}
    def __or__(self, other: Flow | list | Mapping) -> Flow: ...        # primary | fb / primary | {(E1, E2): fb, ...: d}
    def __mul__(self, count: int) -> Flow[OutT_co]: ...                # step * n（固定循环 n 次）
    def __call__(self, *args: Any, **kwargs: Any) -> Flow[OutT_co]: ... # 唯一声明式参数绑定入口
    def compile(self) -> CompiledFlow: ...
    def to_mermaid(self, *, direction: str = "LR") -> str: ...
    def run(self, /, *args: Any, **kwargs: Any) -> OutT_co: ...
    async def arun(self, /, *args: Any, **kwargs: Any) -> OutT_co: ...
```

### 2.3 组合器 `par`、`named`、`safe`、`loop`、`ext`

```signature
def par(*branches: Flow | list) -> Flow[tuple[Any, ...]]: ...
def named(alias: str, target: Flow[OutT] | list) -> Flow[OutT]: ...
def safe(target: Flow[OutT] | list) -> Flow[Result[OutT]]: ...
def loop(
    body: Flow[OutT] | list,
    *,
    until: Callable[[Any], Any] | None = None,
    max_steps: int = 100,
) -> Flow[OutT]: ...
def ext(
    kind: str,
    name: str,
    *,
    config: Mapping[str, Any] | None = None,
    children: Sequence[Flow | list] = (),
    pipe_out: Literal["single", "empty"] = "single",
    child_pipe: Literal["inherit", "single", "empty"] = "inherit",
) -> Flow[Any]: ...
```

```python
from streamlet import loop, named, node, par, safe


@node
def inc(x: int) -> int:
    return x + 1


@node
def mul(x: int, factor: int = 2) -> int:
    return x * factor


@node
def combine(a: int, b: int, seed: int) -> int:
    return a + b + seed


first = named("seed", inc)
flow = first >> par(inc, mul(factor=3)) >> combine(seed=first.out)
assert flow.run(2) == (4 + 9 + 3)
assert (inc * 3).run(0) == 3
assert loop(inc, until=lambda v: v == 4, max_steps=10).run(1) == 4
assert safe(inc).run(9).unwrap() == 10
```

---

## 3. 运行时与执行上下文（`streamlet.runtime` / `streamlet.spi`）

### 3.1 `Runtime` 与 `current_runtime()`

```signature
class Runtime:
    def __init__(
        self,
        runner: FlowRunner | None = None,
        *,
        default_executor: Executor | None = None,
        executors: Sequence[Executor] = (),
        middlewares: Sequence[Middleware] | None = None,
        resources: Mapping[str, Any] | None = None,
        extensions: Mapping[str, ExtensionHandler] | None = None,
        resolve_value: ValueResolverFn | None = None,
        concurrency: int | None = None,
        strict_tags: bool = False,
        validate: bool = True,
    ) -> None: ...

    def with_(self, **overrides: Any) -> Runtime: ...
    def run(self, flow: FlowLike, /, *args: Any, **kwargs: Any) -> Any: ...
    async def arun(self, flow: FlowLike, /, *args: Any, **kwargs: Any) -> Any: ...
    def execute(
        self, flow: FlowLike, args: Sequence[Any] = (), kwargs: Mapping[str, Any] | None = None,
        *, run_id: str | None = None, flow_name: str | None = None,
        metadata: Mapping[str, Any] | None = None, flow_timeout: float | None = None,
    ) -> Any: ...
    async def aexecute(
        self, flow: FlowLike, args: Sequence[Any] = (), kwargs: Mapping[str, Any] | None = None,
        *, run_id: str | None = None, flow_name: str | None = None,
        metadata: Mapping[str, Any] | None = None, flow_timeout: float | None = None,
    ) -> Any: ...
```

- `Runtime` 构造后全量不可变，只读属性包括 `.runner`、`.default_executor`、`.executors`、`.middlewares`、`.resources`、`.extensions`、`.resolve_value`、`.concurrency`、`.strict_tags`。
- 未传 `middlewares` 时，默认挂载 `default_middlewares(validate=validate)`；传入 `middlewares=[...]` 则完全接管中间件列表（如 `middlewares=()` 清空）。
- 同时传入自定义 `runner` 与本地参数（或对自定义 `runner` 调用本地选项 `with_()`）立即抛 `WiringError`；需要组合时请用标准 Python 包装 `LocalRunner` 后传入 `Runtime(runner=...)`。
- 同步桥 `run()`/`execute()` 基于 `anyio.run()`，若当前线程已运行事件循环则抛 `WiringError` 引导改用 `arun()`/`aexecute()`。
- 支持 `with rt:` 上下文切换 `current_runtime()`；禁止在 `@node` 内重入调用同一有界 `Runtime(concurrency=N)`（抛 `WiringError`）。

### 3.2 `FlowContext`、`NodeContext` 与 `current_flow()`

```signature
@dataclass(frozen=True, slots=True)
class NodeContext:
    path: str
    attempt: int = 1
    def remaining_timeout(self) -> float | None: ...
    def is_cancelled(self) -> bool: ...

@dataclass(frozen=True, slots=True)
class FlowContext:
    run_id: str
    name: str
    node: NodeContext
    metadata: Mapping[str, Any] = EMPTY_MAP
    def resource(self, key: str) -> Any: ...

def current_flow() -> FlowContext: ...
def use_flow_context(ctx: FlowContext) -> ContextManager[FlowContext]: ...
```

```python
from streamlet import Runtime, current_flow, node


@node
def inspect_ctx(x: int) -> tuple[str, int, str]:
    ctx = current_flow()
    return (ctx.run_id, x + ctx.resource("delta"), str(ctx.metadata.get("env", "dev")))


rt = Runtime(resources={"delta": 5})
rt2 = rt.with_(resources={"delta": 10})
with rt2:
    run_id, total, env = inspect_ctx.run(2)
    assert run_id and (total, env) == (12, "dev")
res = rt2.execute(inspect_ctx, args=(2,), run_id="run-42", metadata={"env": "prod"})
assert res == ("run-42", 12, "prod")
```

---

## 4. 不可变 Flow IR 与静态编译器（`streamlet.ir` / `streamlet.compiler`）

### 4.1 `streamlet.ir`

- **`EMPTY_MAP` / `freeze_mapping`**：基于 `immutables.Map` 的不可变、可哈希、可序列化只读映射。
- **11 冻结 AST 节点**：`NodeExpr`、`Bind`、`Seq`、`Par`、`Map`、`Route`、`Catch`、`Safe`、`Loop`、`Named`、`ExtExpr`。
- **`NodeSpec`**：`id`, `name`, `fn`, `is_async`, `tags`, `retry`, `timeout_s`, `void`, `meta`；`meta` 与 `ExtExpr.config` 深度冻结标准容器，`__deepcopy__` 直接保留 `fn` 身份。
- **`RetryPolicy`**：`max_attempts=3`, `backoff_s=0.1`, `backoff_factor=2.0`, `max_backoff_s=30.0`, `max_duration=None`, `retry_on=(Exception,)`, `jitter=0.0`；拒绝非 `Exception` 的 `BaseException`。
- **路径与拓扑**：`format_step_path` / `parse_step_path`（单次转义严格双射）、`topology_digest(expr)`、`walk_expr(expr)`、`iter_children_with_segments(expr)`、`extract_subflow_expr(value)`。

### 4.2 `streamlet.compiler`

```signature
class PipeMode(str, Enum):
    NONE = "none"
    SINGLE = "single"
    UNPACK_PAR = "unpack_par"
    DISCARD = "discard"

@dataclass(frozen=True, slots=True)
class ResolvedRef:
    target_static_path: StepPath
    scope_depth: int
    rel_path: StepPath

@dataclass(frozen=True, slots=True)
class CompiledFlow:
    expr: Expr
    topology_digest: str
    node_specs: Mapping[str, NodeSpec]
    pipe_modes: Mapping[StepPath, PipeMode]
    loop_repeat_modes: Mapping[tuple[StepPath, StepPath], PipeMode]
    resolved_refs: Mapping[StepPath, ResolvedRef]
    retained_paths: frozenset[StepPath]
    ext_kinds: frozenset[str]

    @property
    def tags(self) -> frozenset[str]: ...

def compile_flow(expr: Expr) -> CompiledFlow: ...
def to_static_path(path: StepPath) -> StepPath: ...
```

```python
from streamlet import named, node
from streamlet.ir import format_step_path, node_segment, parse_step_path, topology_digest


@node(tags="cpu")
def a(x: int) -> int:
    return x + 1


@node
def b(x: int, orig: int) -> int:
    return x + orig


step_a = named("a", a)
compiled = (step_a >> b(orig=step_a.out)).compile()
assert compiled.topology_digest == topology_digest(compiled.expr)
assert len(compiled.retained_paths) == 1
assert compiled.tags == frozenset({"cpu"})

seg = node_segment("my step/v1")
rendered = format_step_path(("s0", seg))
assert rendered == "/s0/@my%20step%2Fv1"
assert parse_step_path(rendered) == ("s0", seg)
```

---

## 5. 5 协议 SPI 与 DTO（`streamlet.spi`）

### 5.1 5 个正交协议

| 协议 | 关键方法 | 说明 |
|---|---|---|
| `FlowRunner` | `async arun(compiled, args, kwargs, *, run_id, flow_name, metadata, flow_timeout)` | 整图执行代理（流级观测或持久化直接包装 `LocalRunner`） |
| `FlowCompiler[T]` | `compile(compiled: CompiledFlow) -> T` | 整图静态编译器 |
| `Executor` | `tags: frozenset[str]` + `async execute(call: NodeCall)` | 按最小多余标签路由的叶子执行器 |
| `Middleware` | `async __call__(call: NodeCall, call_next: NextCall)` | 单一显式有序洋葱拦截器（重试、校验、超时、日志、OTel Span、分布式句柄桥接） |
| `ExtensionHandler` | `async __call__(ctx: ExtensionContext) -> Any` | 解释自定义 `ExtExpr` |

### 5.2 核心 DTO 与工具函数

- **`NodeCall`**：`run_id`, `flow_name`, `step_path`, `spec`, `args`, `kwargs`, `attempt`, `timeout_s`, `retry`, `metadata`, `resources`, `topology_digest`, `cancel_event`, `deadline_mono`, `flow_deadline_mono`。`__reduce__` 剥离进程本地 `cancel_event`/`deadline_mono`/`flow_deadline_mono`。
- **`ExtensionContext`**：`expr`, `step_path`, `run_id`, `flow_name`, `pipe`, `has_pipe`, `entry_args`, `entry_kwargs`, `metadata`, `resources`, `eval_child`, `topology_digest`, `flow_deadline_mono`。
- **`Result[T]` / `ErrorRecord`**：不可变结果与异常快照（`ErrorRecord.from_exception(exc)`、`record.matches(*exc_types)`）。
- **执行与跨进程序列化辅助**：`run_node_callable(call)`、`run_node_callable_sync(call)`、`dumps(obj)`、`loads(data)`（基于 `cloudpickle`）。

```python
from collections.abc import Mapping
from typing import Any

from streamlet import Runtime, node
from streamlet.compiler import CompiledFlow
from streamlet.ir import EMPTY_MAP
from streamlet.local import LocalRunner


class TracingRunner:
    def __init__(self, inner: LocalRunner) -> None:
        self._inner = inner
        self.digests: list[str] = []

    async def arun(
        self,
        compiled: CompiledFlow,
        args: tuple[Any, ...] = (),
        kwargs: Mapping[str, Any] = EMPTY_MAP,
        **opts: Any,
    ) -> Any:
        self.digests.append(compiled.topology_digest)
        return await self._inner.arun(compiled, args, kwargs, **opts)


@node
def echo(x: str) -> str:
    return x.upper()


wrapped = TracingRunner(LocalRunner())
rt = Runtime(runner=wrapped)
assert rt.run(echo, "ok") == "OK"
assert len(wrapped.digests) == 1
```

---

## 6. 默认本地执行套件与 Mermaid（`streamlet.local` / `streamlet.mermaid`）

`streamlet.local` 公开导出 6 个符号：
- `LocalRunner(default_executor=..., executors=(), middlewares=default_middlewares(), resources=EMPTY_MAP, extensions=EMPTY_MAP, resolve_value=None, concurrency=None, strict_tags=False)`
- `LocalExecutor(tags=None)`（同步节点经由 `anyio.to_thread.run_sync(..., abandon_on_cancel=True)` 执行）
- `RetryMiddleware()`
- `TimeoutMiddleware()`（基于 `anyio.fail_after`，不吞没业务自带 `TimeoutError`）
- `LoggingMiddleware(logger_name="streamlet", level=logging.INFO)`
- `default_middlewares(outer=(), attempt=(), *, validate=True)`：返回 `(*outer, RetryMiddleware(), [PydanticValidationMiddleware()], *attempt, TimeoutMiddleware())`

`streamlet.mermaid` 公开导出 `MermaidCompiler(direction="LR")` 与 `render_mermaid(target, *, direction="LR")`。

```python
from streamlet import node
from streamlet.mermaid import MermaidCompiler


@node
def fetch(x: int) -> int:
    return x


@node
def save(x: int) -> int:
    return x


diagram = MermaidCompiler(direction="TD").compile((fetch >> save).compile())
assert diagram.startswith("flowchart TD")
assert "fetch" in diagram and "save" in diagram
```

---

## 7. 内置 Pydantic v2 校验中间件（`streamlet.validation`）

`pydantic>=2.11.7,<3` 已作为核心依赖内置，默认开箱即在 `default_middlewares()` 中启用。

```signature
class PydanticValidationMiddleware:
    def __init__(
        self,
        *,
        validate_outputs: bool = True,
        skip_value: Callable[[Any], bool] | None = None,
    ) -> None: ...

def validate_value(
    value: Any, annotation: Any, *, is_output: bool = False, context: str = ""
) -> Any: ...
def get_type_adapter(annotation: Any) -> TypeAdapter[Any] | None: ...
def clear_adapter_cache() -> None: ...
```

- 默认位于 `RetryMiddleware` 与 `TimeoutMiddleware` 之间：`OutputValidationError` 列入 `RetryPolicy.retry_on` 时开箱即触发自愈重试，`InputValidationError` 恒不重试。
- 通过 `Runtime(validate=False)` 可关闭默认校验，通过 `@node(meta={"validate": False})` 可单节点豁免，通过 `skip_value` 回调可跳过分布式句柄，动态子流返回值自动跳过输出校验。
- PEP 563 下遇到无法解析的局部前向引用时发出一次性去重 `RuntimeWarning`。

```python
from pydantic import BaseModel

from streamlet import Runtime, node


class User(BaseModel):
    name: str
    age: int


@node
def greet(user: User) -> str:
    return f"Hi {user.name} ({user.age})"


assert Runtime().run(greet, {"name": "Ada", "age": "36"}) == "Hi Ada (36)"
```

---

## 8. 异常与控制流信号体系（`streamlet.exceptions`）

| 类型 | 基类 | 默认 `retryable` | 说明 |
|---|---|---|---|
| `StreamletError` | `Exception` | `False` | 框架异常基类，全部支持 pickle / cloudpickle 往返 |
| `WiringError` | `StreamletError` | `False` | 静态编译、作用域、绑定、事件循环重入或路由接线错误（硬不可重试、不被 Catch/Safe 吞没） |
| `InputValidationError` | `StreamletError` | `False` | 节点入参校验失败（硬不可重试） |
| `OutputValidationError` | `StreamletError` | `False` | 节点出参校验失败（列入 `RetryPolicy.retry_on` 时允许自愈重试） |
| `NodeTimeoutError` | `StreamletError, TimeoutError` | `True` | 单次尝试超时 |
| `FlowTimeoutError` | `StreamletError, TimeoutError` | `False` | 整条流总超时（硬不可重试、不被 Catch/Safe 吞没） |
| `RetryExhaustedError` | `StreamletError` | `False` | 重试耗尽或超 `max_duration`（跨进程反序列化保留 `__cause__ = last_exception`） |
| `SyncAwaitableError` | `StreamletError, TypeError` | `False` | 同步节点返回协程/awaitable（硬不可重试） |
| `FlowControlSignal` | `BaseException` | N/A | 单一非故障控制流信号（如 HITL 挂起），绕过 `Catch`/`Safe`/`RetryMiddleware` |

```python
from streamlet import Runtime, node, par, safe
from streamlet.dsl import ext
from streamlet.exceptions import FlowControlSignal


async def wait_handler(ctx: object) -> None:
    raise FlowControlSignal("await-approval")


@node
def fallback() -> str:
    return "fallback"


rt = Runtime(extensions={"wait": wait_handler})
w = ext("wait", "human")

try:
    rt.run(safe(w))
except FlowControlSignal as sig:
    assert sig.args[0] == "await-approval"

try:
    rt.run(par(w, w) | fallback)
except FlowControlSignal as sig:
    assert sig.args[0] == "await-approval"
```
