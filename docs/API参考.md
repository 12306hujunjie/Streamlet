# Streamlet API 参考

> 本文档为 Streamlet v2 公共接口与运行时契约的**唯一事实源**，完整覆盖 `streamlet.__all__` 全部 30 个公开符号。

## `@node` 装饰器与 `Node`

```signature
node(
    func: Callable[P, R] | None = None,
    *,
    name: str | None = None,
    tags: Iterable[str] | str | None = None,
    retry: int | RetryConfig | None = None,
    timeout: float | None = None,
) -> Node[P, R] | Callable[[Callable[P, R]], Node[P, R]]
```

| 参数 | 类型 | 默认值 | 契约说明 |
|------|------|--------|---------|
| `func` | `Callable[P, R] \| None` | `None` | 目标函数（同步、协程、生成器或返回 `Flow[OutT]`）；省略时返回装饰器 |
| `name` | `str \| None` | 函数名 | 节点标识及命名生产者键；多生产者同名会触发 `WiringError` |
| `tags` | `Iterable[str] \| str \| None` | `None` | 规范化为 `frozenset[str]` 能力标签；单个字符串如 `"gpu"` 视为单元素集合，拒绝空白串（`ValueError`）与 `bytes`/非 `str`（`TypeError`） |
| `retry` | `int \| RetryConfig \| None` | `None` | 整数须 `>= 1`（拒绝 `bool`）；等价于 `RetryConfig(retry_count=n)` |
| `timeout` | `float \| None` | `None` | 单次执行总预算（秒，须 `> 0`，拒绝 `bool`），含重试与退避等待 |

### `Node[P, R]` 运行与方法契约

- **组合方法**：`>>` / `__rrshift__`（构建 `Flow`）、`* n`（`loop(self, max_steps=n)`，`n >= 1`）、`.try_() -> Node[P, Result[R]]`（故障隔离）、`.with_tags(tags) -> Node[P, R]`（返回替换后 `tags` 的不可变副本）、`.bind(**kwargs)`（不可变预绑定，未知键抛 `WiringError`）、`.map(*, over=None)`（动态扇出）、`.with_engine(engine)`、`.to_mermaid()`。
- **执行入口**：`node.run(*args, **kwargs)` 同步阻塞执行（loop 内调用抛 `RuntimeError`）；`await node.arun(...)` 异步执行；`node(...)` 对普通纯同步节点始终同步运行，对异步节点或返回 `Flow[OutT]` 的同步子流工厂节点走 `Flow` 执行（在 loop 外走 `asyncio.run`、loop 内返回协程）。
- **运行时不变式**：
  - 入口/出口均通过 Pydantic `TypeAdapter` 校验，分别抛 `ValidationInputException` / `ValidationOutputException`；安全解析 `from __future__ import annotations` 局部延迟注解并保留 `Annotated[...]` 元数据。
  - 同步节点若返回 awaitable，立即关闭协程并在**重试循环外**直接抛 `TypeError`。
  - 异步超时使用 `asyncio.timeout` + `cm.expired()`（Py 3.10 回退 `create_task`），仅预算到期抛 `NodeTimeoutException`，用户主动抛出的 `TimeoutError` 原样透传。
  - 同步超时在 `threading.Thread(daemon=True)` 中运行并通过 `contextvars.copy_context()` 复制上下文快照（不回写主线程）；超时后通过协同 `threading.Event` 立即中止后台后续重试。
  - `Node` / `Flow` 不可 pickle 序列化（`__reduce__` 抛 `TypeError`）。

```python
from __future__ import annotations

from typing import Annotated, Any
from pydantic import BaseModel, Field
from streamlet import RetryConfig, node

class User(BaseModel):
    name: str
    age: int

def raw_payload() -> Any:
    return {"name": "Alice", "age": "30"}

@node(tags="cpu", retry=RetryConfig(retry_count=2, retry_delay=0.0, exception_types=(RuntimeError,)))
def load_user(prefix: str) -> User:
    data = raw_payload()
    data["name"] = f"{prefix}:{data['name']}"
    return data

@node
def check_score(score: int) -> Annotated[int, Field(gt=0)]:
    return score

assert load_user.spec.tags == frozenset({"cpu"})
assert load_user.with_tags(["gpu", "fp16"]).spec.tags == frozenset({"gpu", "fp16"})
assert load_user.bind(prefix="v2")() == User(name="v2:Alice", age=30)
assert check_score(10) == 10
```

## `Flow` 与 DSL 算符

```signature
class Flow(Generic[OutT]):
    graph: GraphSpec
    engine: Engine | None
    wiring: WiringPlan
    name: str
    __signature__: inspect.Signature

    @classmethod
    def from_graph(cls, graph: GraphSpec, *, engine: Engine | None = None) -> Flow[Any]: ...
    def __rshift__(self, other: Step) -> Flow[Any]: ...
    def __rrshift__(self, other: Step) -> Flow[OutT]: ...
    def __mul__(self, times: int) -> Flow[OutT]: ...
    def try_(self) -> Flow[Result[OutT]]: ...
    def bind(self, **kwargs: Any) -> Flow[OutT]: ...
    def map(self, *, over: str | None = None) -> Flow[list[OutT]]: ...
    def with_engine(self, engine: Engine) -> Flow[OutT]: ...
    def to_mermaid(self) -> str: ...
    def run(self, *args: Any, **kwargs: Any) -> OutT: ...
    async def arun(self, *args: Any, **kwargs: Any) -> OutT: ...
    def __call__(self, *args: Any, **kwargs: Any) -> Any: ...

def loop(
    step: Node[Any, Any] | Flow[Any] | Sequence[Any],
    *,
    max_steps: int,
    until: Callable[[Any], Any] | Node[Any, Any] | None = None,
) -> Flow[Any]: ...
```

| 算符 / 组合 | 行为契约 |
|------------|---------|
| `a >> b` | 顺序边；复用 `Flow` 时深克隆顶点 ID 并保留 `.bind()` / `.with_engine()`，组合不同 `Engine` 实例抛 `WiringError`；多顶点 `.try_()` 封装为原子 `SubflowVertex`，`loop(...).try_()` 直接启用 `LoopVertex(try_mode=True)` 隔离为 `Result[T]` |
| `[a, b]` | 并行分支：隔离克隆可变状态（`dict`/`list`/`set`/`bytearray`/`BaseModel`/`dataclass`），任一异常立即取消 sibling；同构输出 `T` 聚为 `list[T]`，异构输出合并各自命名与 Domain 产出到父作用域 |
| `a >> {k: b, ...: d}` | 按 `a` 输出值路由；`...` 为默认分支，未命中、无默认或路由键不可哈希均抛 `LookupError`；未选中分支发出 `TaskStatus.SKIPPED` |
| `step * n` / `loop(...)` | 最多迭代 `max_steps`（`>= 1`）轮；每轮后求值 `until`（支持同步/异步/Node），兼容产出仅在循环内结转，不覆盖下游流输入；流级 `loop(...).bind(...)` 仅为第 1 轮提供初始种子并保持后续轮次结转，节点级 `loop(fn.bind(...))` 每轮固定常量；多参数同类型循环入口须先用 `.bind(...)` 固定常量参数（否则抛 `WiringError`），且对已消除全部入参的 0 参闭环流再重复（`bound_loop * n`）时每轮从该绑定种子重新执行 |
| `.map(over=...)` | 消费上游 `Sequence[E]` 并行扇出，广播参数隔离传入；映射子流时直接复用当前激活 `Engine` 执行，输出 `list[ItemOut]` |
| `-> Flow[OutT]` | 动态子流：构建期下游按 `OutT` 装配，运行时在隔离作用域执行返回子图并校验输出 |

## 闭环 `typing` 自动装配契约

1. **Domain vs Carrier 类型分类**：
   - **Domain 类型**：`BaseModel`、`dataclass`、`TypedDict`、`Enum`、`NamedTuple`、`NewType`、自定义类、`Annotated[Domain, ...]`、`Optional[Domain]` / `Domain | None`，以及携带 Domain 元素的容器（`list[Domain]`、`Result[Domain]`）。
   - **Carrier 类型**：基础类型（`int`、`str`、`float`、`bool`、`dict`、`list`、`Any`、`object` 等）及仅由 Carrier 构成的容器/联合。跨多步引用 Carrier 产出必须通过**同名参数**或 `.bind()`。
2. **五级参数解析顺序**：① 节点 `.bind(**kwargs)` → ② 上游同名生产者（`param.name == producer_name`，可消解同 Domain 多生产者歧义，冲突抛 `WiringError`，消费 `last_output` 时不重复走管道）→ ③ 作用域唯一 Domain 类型匹配（多生产者未消歧抛 `WiringError`）→ ④ 紧邻单参管道传递（分支入口 `allow_pipe=False`）→ ⑤ 按拓扑序提升至 `Flow.__signature__`（任一消费节点无默认值则保持必填，可用 `flow.bind()` 绑定）。
3. **分支 SSA 汇合与 `.try_()`**：
   - `{...}` 汇合后：**全分支共同产出**进入保证作用域；**仅部分分支产出**进入部分作用域，下游消费该参数**必须提供默认值**，否则构建期抛 `WiringError`。
   - `.try_()` 将有效产出包装为 `Result[T]` 参与上游校验与下游装配（含 `list[Result[T]]` 内部 `T` 校验）；`CancelledError`、`KeyboardInterrupt`、`SystemExit` 仍向上传播。

```python
from __future__ import annotations

from dataclasses import dataclass
from streamlet import Flow, WiringError, loop, node

@dataclass
class Draft:
    text: str
    score: int

@node
def polish(draft: Draft) -> Draft: return Draft(text=draft.text.strip(), score=draft.score + 1)
@node
def route(x: int) -> str: return "a" if x > 0 else "b"
@node
def branch_a() -> Draft: return Draft("from-a", 1)
@node
def branch_b() -> str: return "from-b"
@node
def need_draft(draft: Draft) -> str: return draft.text
@node
def opt_draft(draft: Draft = Draft("default", 0)) -> str: return draft.text
@node
def build_sub(draft: Draft) -> Flow[str]: return polish >> need_draft

assert loop(polish, max_steps=5, until=lambda d: d.score >= 3)(Draft(" hi ", 1)) == Draft("hi", 3)
try:
    _ = route >> {"a": branch_a, "b": branch_b} >> need_draft
    raise AssertionError("expected WiringError")
except WiringError:
    pass
ssa_flow = route >> {"a": branch_a, "b": branch_b} >> opt_draft
assert ssa_flow(1) == "from-a" and ssa_flow(-1) == "default"
assert build_sub(Draft(" sub ", 2)) == "sub"
```

## `RetryConfig` 与 `Result[T]`

```signature
@dataclass(frozen=True)
class RetryConfig:
    retry_count: int = 3; retry_delay: float = 1.0
    exception_types: tuple[type[Exception], ...] = (Exception,)
    backoff_factor: float = 1.0; max_delay: float = 60.0
    def should_retry(self, exception: Exception) -> bool: ...
    def get_delay(self, attempt: int) -> float: ...

@dataclass(frozen=True)
class Result(Generic[T]):
    ok: bool; value: T | None = None; error: Exception | None = None; node_name: str | None = None
    def unwrap(self) -> T: ...
```

- `RetryConfig.should_retry` 优先检查异常实例或类的 `retryable` 属性（非 `None` 时直接决定），否则检查 `isinstance(exception, exception_types)`；`get_delay(attempt)` 返回 `min(retry_delay * backoff_factor ** attempt, max_delay)`。
- `Result[T]` 经 Pydantic `TypeAdapter(..., revalidate_instances="always")` 校验内部 `T`；`unwrap()` 成功返回值，失败重抛 `error`。

## `Engine`、IR 与插件协议

```signature
class TaskStatus(str, Enum):
    PENDING, QUEUED, RUNNING, RETRYING, COMPLETED, FAILED, CANCELLED, SKIPPED

@dataclass(frozen=True) class TaskEvent:
    vertex_id: str; node_name: str; status: TaskStatus
    tags: frozenset[str] = field(default_factory=frozenset); attempt: int = 1; error: str | None = None

@dataclass(frozen=True) class ValueArtifact(Generic[T]): value: T
@dataclass(frozen=True) class RefArtifact(Generic[T]): uri: str; metadata: dict[str, Any]
@dataclass(frozen=True) class StreamArtifact(Generic[T]): stream: Any; metadata: dict[str, Any]
Artifact: TypeAlias = ValueArtifact[T] | RefArtifact[T] | StreamArtifact[T]

@dataclass(frozen=True) class ExecutionContext:
    run_id: str; vertex_id: str; attempt: int; artifact_store: ArtifactStore; metadata: dict[str, Any]

class Runner(Protocol):
    async def execute(self, spec: NodeSpec, args: tuple[Any, ...], kwargs: dict[str, Any], context: ExecutionContext) -> Artifact[Any]: ...
class ArtifactStore(Protocol):
    async def put(self, value: Any, port: PortSpec, *, run_id: str, key: str) -> Artifact[Any]: ...
    async def get(self, artifact: Artifact[Any], port: PortSpec) -> Any: ...
class FlowPlugin(Protocol):
    def on_flow_start(self, graph: GraphSpec, run_id: str) -> Any: ...
    def on_task_event(self, event: TaskEvent) -> Any: ...
    def on_flow_end(self, graph: GraphSpec, run_id: str, error: BaseException | None = None) -> Any: ...

class Engine:
    def __init__(self, default_runner: Runner | None = None, *, runners: Sequence[tuple[Iterable[str] | str, Runner] | Runner] | Mapping[Any, Runner] | None = None, artifact_store: ArtifactStore | None = None, plugins: Sequence[FlowPlugin] | None = None, strict_tags: bool = False, max_steps: int = 10_000) -> None: ...
    @property
    def runners(self) -> tuple[tuple[frozenset[str], Runner], ...]: ...
    def register_runner(self, runner: Runner, tags: Iterable[str] | str | None = None) -> None: ...
    def run(self, target: GraphSpec | Flow[Any], *args: Any, wiring: WiringPlan | None = None, **kwargs: Any) -> Any: ...
    async def arun(self, target: GraphSpec | Flow[Any], *args: Any, wiring: WiringPlan | None = None, **kwargs: Any) -> Any: ...
```

- **能力匹配与统一调度契约**：
  - `Engine` 对**所有** `Runner`（含任务节点、动态子流工厂及 `Node`/`NodeSpec` 谓词）统一执行 Pydantic 输入校验、递增 `ExecutionContext.attempt` 与 `TaskStatus.RETRYING` 的重试循环以及总 `timeout` 预算；Pydantic 返回值校验仅对 `ValueArtifact`（非子流/非流式）触发，`RefArtifact` 与 `StreamArtifact` 在 `Engine` 中不做急切物化校验以保持零拷贝引用与流式语义；`on_flow_end(..., error: BaseException | None)` 在取消时同样触发。
  - `Runner.execute` 为 `async` 协程且 `Engine` 超时为协同取消：自定义 `Runner` 若包装阻塞同步操作，应通过 `asyncio.to_thread(...)` 卸载以保持事件循环可中断。
  - `Engine.register_runner(runner, tags=None)` 校验 `Runner` 并规范化 `tags`（省略时读 `runner.tags`，空集合抛 `ValueError`）；只读属性 `Engine.runners` 按注册序返回 `(frozenset[str], Runner)`。节点无 `tags` 走 `default_runner`（默认 `LocalRunner`），有 `tags` 按 `node.tags <= worker_tags` 且额外标签最少 `(len(worker_tags) - len(node.tags), reg_index)` 匹配；无匹配且 `strict_tags=True` 抛 `WiringError`，否则回退 `default_runner`。
  - `InMemoryArtifactStore` 为默认存储实现，遇到外部 `RefArtifact` 时抛 `TypeError`。
- **IR 与预留缝（Cyclic & Streaming）**：`PortSpec`、`NodeSpec`（`tags: frozenset[str]`、`kind: Literal["sync", "async", "sync_stream", "async_stream"]`）、`GraphSpec`（提供 `to_mermaid()` 渲染与 `with_back_edge(from_id, to_id, *, when=None, max_jumps=100)` 添加 `BackEdgeTransition` 并由 `Flow.from_graph(graph)` 有限步执行，越界抛 `MaxStepsExceededException`）；生成器 / `AsyncIterator` 节点产出 `StreamArtifact`，`LocalRunner` 显式抛 `NotImplementedError`，由自定义 `Runner` 实现。

```python
from typing import Any
from streamlet import (
    Artifact, ArtifactStore, Engine, ExecutionContext, Flow, GraphSpec,
    MaxStepsExceededException, NodeSpec, PortSpec, RefArtifact, TaskEvent,
    TaskStatus, ValueArtifact, node,
)

class DictRefStore:
    def __init__(self) -> None: self.blobs: dict[str, Any] = {}
    async def put(self, value: Any, port: PortSpec, *, run_id: str, key: str) -> Artifact[Any]:
        del port
        uri = f"mem://{run_id}/{key}"
        self.blobs[uri] = value
        return RefArtifact(uri=uri)
    async def get(self, artifact: Artifact[Any], port: PortSpec) -> Any:
        del port
        return self.blobs[artifact.uri] if isinstance(artifact, RefArtifact) else artifact.value

class TaggedWorker:
    def __init__(self, label: str, tags: set[str], log: list[str]) -> None:
        self.label, self.tags, self.log = label, frozenset(tags), log
    async def execute(self, spec: NodeSpec, args: tuple[Any, ...], kwargs: dict[str, Any], context: ExecutionContext) -> Artifact[Any]:
        del context
        self.log.append(self.label)
        return ValueArtifact(value=spec.fn(*args, **kwargs))

class TracePlugin:
    def __init__(self) -> None: self.events: list[TaskEvent] = []
    def on_flow_start(self, graph: GraphSpec, run_id: str) -> None: del graph, run_id
    def on_task_event(self, event: TaskEvent) -> None: self.events.append(event)
    def on_flow_end(self, graph: GraphSpec, run_id: str, error: BaseException | None = None) -> None: del graph, run_id, error

@node(tags={"math", "fast"})
def inc(x: int) -> int: return x + 1
@node
def dbl(x: int) -> int: return x * 2

store, plugin, picked = DictRefStore(), TracePlugin(), []
assert isinstance(store, ArtifactStore)
engine = Engine(artifact_store=store, plugins=[plugin])
engine.register_runner(TaggedWorker("broad", {"math", "fast", "gpu"}, picked))
engine.register_runner(TaggedWorker("exact", {"math", "fast"}, picked))
assert len(engine.runners) == 2 and (inc >> dbl).with_engine(engine)(3) == 8 and picked == ["exact"]

base = (inc >> dbl).graph
assert isinstance(base.vertices[base.entry_id].spec, NodeSpec)
cyclic = Flow.from_graph(
    base.with_back_edge(base.output_vertex_ids[0], base.entry_id, when=lambda v: v < 10, max_jumps=5),
    engine=Engine(artifact_store=store, plugins=[plugin]),
)
assert cyclic(1) == 10 and any(e.status == TaskStatus.COMPLETED and e.tags == frozenset({"math", "fast"}) for e in plugin.events)
bounded = Flow.from_graph(base.with_back_edge(base.output_vertex_ids[0], base.entry_id, max_jumps=1))
try:
    bounded(1)
    raise AssertionError("expected MaxStepsExceededException")
except MaxStepsExceededException:
    pass
```

## 异常体系

| 异常 | 基类 | 默认 `retryable` | 特有属性与触发时机 |
|------|------|----------------|-------------------|
| `StreamletException` | `Exception` | `False` | `node_name`, `context: dict[str, Any]`（全部框架异常基类） |
| `WiringError` | `StreamletException` | `False` | 构建期/装配期类型冲突、未知 `.bind()` 键、缺失 `strict_tags` runner |
| `ValidationInputException` | `StreamletException` | `False` | `validation_error`；节点输入 Pydantic 校验失败 |
| `ValidationOutputException` | `StreamletException` | `False` | `validation_error`；节点输出或动态子流返回值校验失败 |
| `UserBusinessException` | `StreamletException` | `True` | 支持实例构造参数 `retryable: bool \| None = None` 覆盖 |
| `NodeTimeoutException` | `StreamletException` | `False` | `timeout_seconds`；节点执行预算耗尽 |
| `NodeRetryExhaustedException` | `StreamletException` | `False` | `retry_count`, `last_exception`；重试次数耗尽 |
| `MaxStepsExceededException` | `StreamletException` | `False` | `steps`, `max_steps`；`Engine.max_steps` 或 `with_back_edge.max_jumps` 越界 |
