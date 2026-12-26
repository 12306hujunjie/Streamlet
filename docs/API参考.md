# Streamlet v3 API 参考

> 本文档覆盖 Streamlet v3 顶层 **15** 个公开符号及全部子模块（`dsl`、`runtime`、`context`、`ir`、`compiler`、`spi`、`plugins`、`mermaid`、`ext.pydantic`、`exceptions`）的精确签名、行为契约与可运行示例。所有 ```` ```python ```` 代码块均由 `tests/test_docs_examples.py` 自动执行验证。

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
    Runtime,         # 不可变执行运行时（托管 Tier 1 运行器与 Tier 2 插件）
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

- 支持同步函数、异步 `async def` 函数以及实现 `async def __call__` 或同步 `__call__` 的可调用对象；拒绝 `functools.partial`、非可调用对象及（异步）生成器（抛 `WiringError`）。
- 自动记录模块级函数的 `callable_ref = (module, qualname)`，跨进程 `pickle` 反序列化时自动解包 `@node` 遮蔽的原始函数。
- `Node` 属性：`.spec: NodeSpec`、`.fn`、`.id: str`、`.name: str`、`.expr: NodeExpr`、`.out: OutputRef`。
- `void=True`：执行函数并允许中间件（如校验插件）校验其返回，随后清空下游管道（顶层归约为 `None`，不覆写下游带默认值的参数，下游 `ExtExpr` 看到 `has_pipe=False`）。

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
    def compile(self, *, portable: bool = False) -> CompiledFlow: ...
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

## 3. 运行时与执行上下文（`streamlet.runtime` / `streamlet.context`）

### 3.1 `Runtime` 与 `current_runtime()`

```signature
class Runtime:
    def __init__(
        self,
        runner: FlowRunner | None = None,
        *,
        executors: Sequence[Executor] = (),
        default_executor: Executor | None = None,
        middlewares: Sequence[Middleware] = (),
        observers: Sequence[Observer] = (),
        plugins: Sequence[Plugin] = (),
        resources: Mapping[str, Any] | None = None,
        extensions: Mapping[str, ExtensionHandler] | None = None,
        resolver: ValueResolver | None = None,
        concurrency: int | None = None,
        strict_tags: bool = False,
        use_defaults: bool = True,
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

- `Runtime` 构造后全量冻结，只读属性包括 `.runner`、`.components`、`.executors`、`.default_executor`、`.resolver`、`.middlewares`、`.observers`、`.plugins`、`.resources`、`.extensions`、`.concurrency`、`.strict_tags`。
- `rt.with_(runner=None)` / `default_executor=None` / `resolver=None` 会显式清除此前由 `Plugin` 注入的对应槽位，回落到默认行为。
- 使用跨进程/分布式 `Executor` 时，注入到 `Runtime(resources=...)` 的资源对象需要可 `pickle` 序列化，或由自定义 `Executor` 在发包前裁剪并在远端 Worker 重新注入。
- 支持 `with rt:` 上下文切换 `current_runtime()`；禁止在 `@node` 内重入调用同一有界 `Runtime(concurrency=N)`（抛 `WiringError`）。
- 传入普通 `FlowRunner`（未实现 `ComposableFlowRunner.with_components`）时禁止混用任何 Tier 2 选项（含 `resources`），否则抛 `WiringError`。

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
    metadata: Mapping[str, Any] = EMPTY_MAPPING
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

- **`FrozenDict` / `EMPTY_MAPPING` / `freeze_mapping`**：纯 stdlib 不可变、可哈希、可 `pickle` 的只读映射。
- **11 冻结 AST 节点**：`NodeExpr`、`Bind`、`Seq`、`Par`、`Map`、`Route`、`Catch`、`Safe`、`Loop`、`Named`、`ExtExpr`。
- **`NodeSpec`**：`id`, `name`, `fn`, `is_async`, `tags`, `retry`, `timeout_s`, `void`, `meta`, `callable_ref`；实现 `__reduce__` 与 `resolve_callable_ref(module, qualname)`。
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
    entry_paths: frozenset[StepPath]
    ext_kinds: frozenset[str]
    tags: frozenset[str]

def compile_flow(expr: Expr) -> CompiledFlow: ...
def to_static_path(path: StepPath) -> StepPath: ...
def validate_portable(target: Expr | CompiledFlow) -> None: ...
```

```python
from streamlet import named, node
from streamlet.ir import format_step_path, node_segment, parse_step_path, topology_digest


@node
def a(x: int) -> int:
    return x + 1


@node
def b(x: int, orig: int) -> int:
    return x + orig


step_a = named("a", a)
compiled = (step_a >> b(orig=step_a.out)).compile()
assert compiled.topology_digest == topology_digest(compiled.expr)
assert len(compiled.retained_paths) == 1
assert len(compiled.entry_paths) == 1

seg = node_segment("my step/v1")
rendered = format_step_path(("s0", seg))
assert rendered == "/s0/@my%20step%2Fv1"
assert parse_step_path(rendered) == ("s0", seg)
```

---

## 5. 两层 SPI 协议与 DTO（`streamlet.spi`）

### 5.1 Tier 1 与 Tier 2 协议

| 协议 | 关键方法 | 说明 |
|---|---|---|
| `FlowRunner` | `async arun(compiled, args, kwargs, *, run_id, flow_name, metadata, flow_timeout)` | 整图执行代理 |
| `ComposableFlowRunner` | `with_components(components: RuntimeComponents) -> FlowRunner` | 组合复用 `Runtime` 装配的 Tier 2 组件 |
| `FlowCompiler[T]` | `compile(compiled: CompiledFlow) -> T` | 整图静态编译器 |
| `Executor` | `tags: frozenset[str]` + `async execute(call: NodeCall)` | 按最小多余标签路由的叶子执行器 |
| `ValueHandle` / `ValueResolver` | `__streamlet_handle__: bool`；`async resolve(value)` | 零拷贝远端句柄与边界按需物化 |
| `Middleware` | `async __call__(call: NodeCall, call_next: NextCall)` | 洋葱拦截器（`outer` / `attempt` 双槽位） |
| `Observer` | `__call__(event: Event) -> Awaitable[None] \| None` | 异常隔离生命周期观察者 |
| `ExtensionHandler` | `async __call__(ctx: ExtensionContext) -> Any` | 解释自定义 `ExtExpr` |
| `Plugin` | `configure(builder: RuntimeBuilder) -> None` | 构造期一次性装配插件 |

### 5.2 核心 DTO 与工具函数

- **`NodeCall`**：包含 `run_id`, `flow_name`, `step_path`, `spec`, `args`, `kwargs`, `attempt`, `timeout_s`, `retry`, `metadata`, `resources`, `topology_digest`, `cancel_event`, `deadline_mono`, `flow_deadline_mono`, `emit`。实现 `__reduce__` 剥离进程本地句柄（跨进程 `Executor` 如使用不可序列化的 `resources`，需在发包前自行裁剪并在远端重建）。
- **`ExtensionContext`**：包含 `expr`, `step_path`, `run_id`, `flow_name`, `pipe`, `has_pipe`, `entry_args`, `entry_kwargs`, `metadata`, `resources`, `eval_child`, `topology_digest`, `flow_deadline_mono`, `emit`。
- **`RuntimeComponents`**：冻结封装 `default_executor`, `executors`, `middlewares`, `observers`, `resources`, `extensions`, `resolver`, `concurrency`, `strict_tags`。
- **`Result[T]` / `ErrorRecord`**：不可变结果与异常快照（`ErrorRecord.from_exception(exc)`、`record.matches(*exc_types)`）。
- **6 种冻结事件**：`FlowStarted`、`FlowFinished`（含 `FlowStatus.SUSPENDED`）、`NodeStarted`、`NodeRetrying`、`NodeFinished`（含 `NodeStatus.SUSPENDED`）、`NodeSkipped`。
- **执行辅助**：`run_node_callable(call)`、`run_node_callable_sync(call)`、`resolve_callable_ref(module, qualname)`、`is_value_handle(value)`。

```python
from collections.abc import Mapping
from typing import Any

from streamlet import Runtime, node
from streamlet.compiler import CompiledFlow
from streamlet.plugins import InterpreterRunner
from streamlet.spi import RuntimeComponents


class TracingRunner:
    def __init__(self, inner: InterpreterRunner | None = None) -> None:
        self._inner = inner
        self.digests: list[str] = []

    def with_components(self, components: RuntimeComponents) -> "TracingRunner":
        return TracingRunner(InterpreterRunner.from_components(components))

    async def arun(
        self,
        compiled: CompiledFlow,
        args: tuple[Any, ...] = (),
        kwargs: Mapping[str, Any] = {},
        **opts: Any,
    ) -> Any:
        assert self._inner is not None
        self.digests.append(compiled.topology_digest)
        return await self._inner.arun(compiled, args, kwargs, **opts)


@node
def echo(x: str) -> str:
    return x.upper()


rt = Runtime(runner=TracingRunner(), resources={"k": 1})
assert rt.run(echo, "ok") == "OK"
assert isinstance(rt.runner, TracingRunner) and len(rt.runner.digests) == 1
```

---

## 6. 内置纯 stdlib 插件与 Mermaid（`streamlet.plugins` / `streamlet.mermaid`）

`streamlet.plugins` 公开导出 8 个符号：
- `InterpreterRunner`（含 `InterpreterRunner.from_components(components)`）
- `LocalExecutor(tags=None)`
- `RetryMiddleware()`
- `TimeoutMiddleware()`
- `LoggingObserver(logger_name="streamlet", level=logging.INFO)`
- `LoggingPlugin(logger_name="streamlet", level=logging.INFO)`
- `MermaidCompiler(direction="LR")`
- `render_mermaid(target, *, direction="LR")`

`use_defaults=True` 默认洋葱顺序：`outer middlewares -> RetryMiddleware -> attempt middlewares -> TimeoutMiddleware -> Executor.execute`。

```python
from streamlet import node
from streamlet.plugins import MermaidCompiler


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

## 7. 可选 Pydantic v2 校验扩展（`streamlet.ext.pydantic`）

安装：`uv add "streamlet-py[pydantic]"`。

```signature
class PydanticValidationMiddleware:
    def __init__(
        self,
        *,
        validate_outputs: bool = True,
        is_handle: Callable[[Any], bool] | None = None,
    ) -> None: ...

class PydanticPlugin:
    def __init__(
        self,
        *,
        validate_outputs: bool = True,
        is_handle: Callable[[Any], bool] | None = None,
    ) -> None: ...

def validate_value(
    value: Any, annotation: Any, *, is_output: bool = False, context: str = ""
) -> Any: ...
def get_type_adapter(annotation: Any) -> TypeAdapter[Any] | None: ...
def clear_adapter_cache() -> None: ...
```

- `PydanticPlugin` 自动将 `PydanticValidationMiddleware` 挂载于 `stage="attempt"`（重试环内层），使 `OutputValidationError` 可触发自愈重试，同时 `InputValidationError` 恒不重试。
- **注意槽位差异**：若直接传入 `Runtime(middlewares=[PydanticValidationMiddleware()])`，该中间件会挂载在 `outer` 阶段（位于 `RetryMiddleware` 外层），因此 `OutputValidationError` **不会**触发自愈重试；需要自愈重试请使用 `Runtime(plugins=[PydanticPlugin()])`。
- 自动跳过 `@node(meta={"validate": False})`、动态子流返回以及未物化的 `ValueHandle` 句柄。
- PEP 563 下遇到无法解析的局部前向引用时发出一次性去重 `RuntimeWarning`。

```python
from pydantic import BaseModel

from streamlet import Runtime, node
from streamlet.ext.pydantic import PydanticPlugin


class User(BaseModel):
    name: str
    age: int


@node
def greet(user: User) -> str:
    return f"Hi {user.name} ({user.age})"


rt = Runtime(plugins=[PydanticPlugin()])
assert rt.run(greet, {"name": "Ada", "age": "36"}) == "Hi Ada (36)"
```

---

## 8. 异常与控制流信号体系（`streamlet.exceptions`）

| 类型 | 基类 | 默认 `retryable` | 说明 |
|---|---|---|---|
| `StreamletError` | `Exception` | `False` | 框架异常基类，全部支持 `__reduce__` pickle 往返 |
| `WiringError` | `StreamletError` | `False` | 静态编译、作用域、绑定或路由接线错误（硬不可重试、不被 Catch/Safe 吞没） |
| `InputValidationError` | `StreamletError` | `False` | 节点入参校验失败（硬不可重试） |
| `OutputValidationError` | `StreamletError` | `False` | 节点出参校验失败（列入 `RetryPolicy.retry_on` 时允许自愈重试） |
| `NodeTimeoutError` | `StreamletError, TimeoutError` | `True` | 单次尝试超时 |
| `FlowTimeoutError` | `StreamletError, TimeoutError` | `False` | 整条流总超时（硬不可重试、不被 Catch/Safe 吞没） |
| `RetryExhaustedError` | `StreamletError` | `False` | 重试耗尽或超 `max_duration`（跨进程反序列化保留 `__cause__ = last_exception`） |
| `SyncAwaitableError` | `StreamletError, TypeError` | `False` | 同步节点返回协程/awaitable（硬不可重试） |
| `FlowControlSignal` | `BaseException` | N/A | 非故障控制流信号（如 HITL 挂起），绕过 `Catch`/`Safe`/`RetryMiddleware` |
| `FlowControlSignalGroup` | `FlowControlSignal` | N/A | `Par`/`Map` 多路并行挂起信号汇总（不 fail-fast 强杀兄弟分支） |

```python
from streamlet import Runtime, node, par, safe
from streamlet.dsl import ext
from streamlet.exceptions import FlowControlSignal, FlowControlSignalGroup


async def wait_handler(ctx: object) -> None:
    raise FlowControlSignal("await-approval")


@node
def done(x: int) -> int:
    return x + 1


rt = Runtime(extensions={"wait": wait_handler})
w = ext("wait", "human")

try:
    rt.run(safe(w))
except FlowControlSignal as sig:
    assert sig.args[0] == "await-approval"

try:
    rt.run(par(w, done >> w), 1)
except FlowControlSignalGroup as grp:
    assert len(grp.signals) == 2
```
