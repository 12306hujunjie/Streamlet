# Streamlet API 参考

> 本文档为 Streamlet v2 微内核公共接口与运行时契约的**唯一事实源（SSOT）**，完整覆盖顶层 `streamlet` 全部 **15** 个导出与扩展 SPI `streamlet.plugins` 全部 **21** 个导出。

## 1. 导出总览（15 + 21）

### 顶层 `streamlet`（15 个导出）

| 分类 | 导出符号 |
|------|---------|
| 装饰器与核心类型 | `node`、`Node`、`Flow` |
| 控制流与容错组合子 | `loop`、`safe`、`Result` |
| 显式依赖标记 | `Depends` |
| 执行微内核与策略 | `Engine`、`RetryPolicy` |
| 异常层次（6 个） | `StreamletError`、`WiringError`、`NodeValidationError`、`NodeTimeoutError`、`RetryExhaustedError`、`MaxStepsError` |

### 扩展 SPI `streamlet.plugins`（21 个导出）

| 分类 | 导出符号 |
|------|---------|
| 枚举与类型别名 | `TaskStatus`、`NextTaskCall` |
| 不可变图快照 | `FlowGraph`、`GraphNode`、`GraphEdge` |
| 执行与存储 DTO | `ArtifactRef`、`TaskSpec`、`TaskEvent`、`TaskContext` |
| 插件协议（5 个） | `ArtifactStore`、`Worker`、`TaskMiddleware`、`Observer`、`StreamletPlugin` |
| 内置默认实现与工具（7 个） | `InMemoryStore`、`LocalWorker`、`ValidationMiddleware`、`TimeoutMiddleware`、`RetryMiddleware`、`LoggingPlugin`、`render_mermaid` |

## 2. 微内核架构与职责边界

### 2.1 Flask 式微内核与 4 个标准插件槽

Streamlet 核心仅负责将声明式 DSL 编译为只读不可变的 `FlowGraph` 并驱动拓扑执行，运行时通过 `Engine` 上的 4 个标准槽位扩展：

1. **`ArtifactStore`**（`set_store`，默认 `InMemoryStore`）：节点间数据持久化与 `ArtifactRef` 零拷贝引用解引用。每次写入分配单调递增、单次写入的 SSA 唯一键 `f"{seq}:{vertex_id}:{name}"`（并发映射、嵌套映射、并行复用子流与多轮循环均无键冲突）。**终端 `[a, b]`（以及 `loop([a, b])`、`route -> [a, b]`、`fallback | [a, b]`）返回物化后的 `tuple`**；配置包装引用的存储时，单任务、`safe()`、`[step, ...]`、`route -> 单任务`、`loop(单任务)` 与动态子流的顶层返回值仍保留为 `ArtifactRef`（调用方按需经 `store.get(...)` 解引用），其中 `safe()` 与 `[step, ...]` 会先物化**内部**载荷再调用 `store.put(...)`（`route` 键与 `loop` 谓词同样仅在内部求值时解引用）。
2. **`Worker`**（`add_worker(worker, tags=None)`，默认 `LocalWorker`）：按能力标签执行单次任务尝试；返回值可为普通值（由 `Engine` 在中间件洋葱**外层**调用一次 `store.put`）或 `ArtifactRef`（零拷贝透传并跳过急切输出校验与 `store.put`）。
3. **`TaskMiddleware`**（`add_middleware`，FIFO 外包）：洋葱式包裹 `Worker.execute`。
   - `use_defaults=True`（默认）执行顺序：
     `custom_m1 -> custom_m2 -> ... -> ValidationMiddleware -> TimeoutMiddleware -> RetryMiddleware -> Worker.execute`
     （`store.put` 严格位于最外层中间件之外，存储失败绝不会触发任务重试。）
   - `use_defaults=True` 时若再次注册内置 `RetryMiddleware`（通过 `middlewares=...` 或 `add_middleware`），立即抛出 `ValueError` 以防止双重嵌套重试；自定义中间件不受限制。
   - `use_defaults=False` 仅移除默认中间件三件套（`ValidationMiddleware`、`TimeoutMiddleware`、`RetryMiddleware`），**此时 `@node(retry=..., timeout=...)` 与 Pydantic 输入/输出校验均被跳过**，除非用户显式挂载相应中间件；`store` 与 `default_worker` 仍默认装配。
4. **`Observer`**（`add_observer`）：消费 `FlowGraph` 与 `TaskEvent`（含 `duration_ms` 与真实终态 `attempt`）；协议方法默认空实现，支持同步与异步钩子；单个 `Observer` 抛出 `Exception` 会被隔离记录日志而不中断工作流。

扩展插件遵循 Flask 模式：实现 `StreamletPlugin.init_engine(engine)` 在传入的 `engine` 上完成注册与 `engine.extensions` 命名空间写入，不在可复用的插件实例上绑定可变引擎状态。

### 2.2 三方类型职责边界

| 职责 | 归属组件 | 契约说明 |
|------|---------|---------|
| 静态类型检查 | `mypy` / `pyright` | 基于 `Node[P, R]` 与 `Flow[OutT]` 泛型推导与校验 |
| 运行期校验与类型转换 | `ValidationMiddleware`（Pydantic `TypeAdapter`） | 支持 `dict -> BaseModel`、`list -> tuple`、`Literal`、`TypedDict`、`Field(...)` 自动转换及非法输入拦截（如拒绝 `str -> int`）；适配器经 `functools.lru_cache(maxsize=1024)` 缓存（剥离 `Depends`、保留 `Field`），不可构建或不完整的注解会记录 warning 并负缓存为 `None`（跳过校验）；`unhashable` 注解绕过缓存直接构建 |
| 核心装配编译 | `wiring.py` | **仅**做纯结构化 DAG 校验、参数元数装配、`Depends` 解析、容器形态聚合（`list`/`Sequence`/`tuple`）与异常类型 `err` 识别，**不做** PEP-484 子类型推导 |

### 2.3 零隐式 `deepcopy` 契约

框架在作用域切换、并行分支与重试之间**不做任何隐式 `deepcopy`**。共享输入或 `Depends` 产出按引用传递，节点函数**不得原地修改**传入的可变对象（`dict`/`list`/`BaseModel` 等）。

## 3. `@node`、`Node[P, R]` 与 `Flow[OutT]`

```signature
@overload
def node(func: Callable[P, Coroutine[Any, Any, Flow[R]]], *, name: str | None = None, tags: Iterable[str] | str | None = None, retry: int | RetryPolicy | None = None, timeout: float | None = None) -> Node[P, R]: ...
@overload
def node(func: Callable[P, Coroutine[Any, Any, R]], *, name: str | None = None, tags: Iterable[str] | str | None = None, retry: int | RetryPolicy | None = None, timeout: float | None = None) -> Node[P, R]: ...
@overload
def node(func: Callable[P, Flow[R]], *, name: str | None = None, tags: Iterable[str] | str | None = None, retry: int | RetryPolicy | None = None, timeout: float | None = None) -> Node[P, R]: ...
@overload
def node(func: Callable[P, R], *, name: str | None = None, tags: Iterable[str] | str | None = None, retry: int | RetryPolicy | None = None, timeout: float | None = None) -> Node[P, R]: ...
@overload
def node(func: None = None, *, name: str | None = None, tags: Iterable[str] | str | None = None, retry: int | RetryPolicy | None = None, timeout: float | None = None) -> _NodeDecorator: ...
```

| 参数 | 类型 | 默认值 | 契约说明 |
|------|------|--------|---------|
| `func` | `Callable[P, Any] \| None` | `None` | 目标函数（同步、异步或返回 `Flow[OutT]` 的动态子流工厂）；省略时返回装饰器 |
| `name` | `str \| None` | `func.__name__` | 节点逻辑名（用于事件、日志与 Mermaid 展示） |
| `tags` | `Iterable[str] \| str \| None` | `None` | 经 `normalize_tags` 规范化为 `frozenset[str]`；拒绝非 `str`、`bytes`/`bytearray`、空串与纯空白串，**不做自动 `.strip()`**（保留非空原串） |
| `retry` | `int \| RetryPolicy \| None` | `None` | 整数须 `>= 1`（拒绝 `bool`），等价于 `RetryPolicy(max_attempts=n)` |
| `timeout` | `float \| None` | `None` | 总执行预算（秒，有限实数且 `> 0`，拒绝 `bool`/`NaN`/`Inf`），覆盖重试与退避等待 |

`@node` 显式拒绝 `functools.partial`、非可调用对象、生成器/异步生成器函数及流式返回注解（`Iterator`/`Generator`/`AsyncIterator`/`AsyncGenerator`/`AsyncIterable`），并抛出 `TypeError`。当函数 `__qualname__` 含 `"<locals>"` 且存在未解析注解时，至多捕获 **1 层直接调用帧**的 `f_locals`（排除 `builtins` 与函数 `__globals__`）以解析局部前向引用；模块级 `@node` 零栈帧扫描。

```signature
class Node(Generic[P, R]):
    spec: NodeSpec  # 内部类型属性（非 15+21 公开导出）
    name: str
    __signature__: inspect.Signature
    __wrapped__: Callable[..., Any]

    def __call__(self, **kwargs: Any) -> Node[Any, R]: ...
    def run(self, *args: Any, **kwargs: Any) -> R: ...
    async def arun(self, *args: Any, **kwargs: Any) -> R: ...

class Flow(Generic[OutT]):
    name: str
    __signature__: inspect.Signature

    @property
    def graph(self) -> FlowGraph: ...
    def __call__(self, **kwargs: Any) -> Flow[OutT]: ...
    def to_mermaid(self) -> str: ...
    def run(self, *args: Any, **kwargs: Any) -> OutT: ...
    async def arun(self, *args: Any, **kwargs: Any) -> OutT: ...
```

- **唯一声明式绑定入口 `step(k=v)`**：`Node.__call__` 与 `Flow.__call__` 仅接受关键字参数并返回新实例；空调用 `step()` 原样返回 `self`（不递增节点 `uid`，不破坏 `Depends(node_obj)` 引用）；传入位置参数抛出 `TypeError` 并提示使用 `.run(...)` / `await .arun(...)`；未知参数、仅位置参数（`POSITIONAL_ONLY`）或 `Flow` 上已绑定的参数抛出 `WiringError`；**DSL 全链路拒绝 `functools.partial`**（含 `@node`、`>>`、`[...]`、`{...}`、`|`、`safe`、`loop`、`until`），抛出清晰的 `TypeError` 并提示改用 `@node` + `step(k=v)`。
- **执行入口**：`step.run(...)` 与 `await step.arun(...)` 使用默认 `Engine()` 执行（或在自定义 `Engine` 上调用 `engine.run(step, ...)` / `await engine.arun(step, ...)`）。直接运行单 `Node` 仍经过 1 节点 `FlowGraph`、`Observer`、`ArtifactStore` 与全部中间件槽位。在运行中的 asyncio 事件循环内调用 `.run()` 会抛出 `RuntimeError` 并提示改用 `await .arun(...)`。
- **元数据与序列化**：`Node` 通过 `functools.update_wrapper(..., updated=())` 设置 `__wrapped__` 与标准元数据；`Flow.graph` 返回深度不可变只读 `FlowGraph` 快照；`Flow.to_mermaid()` 调用 `render_mermaid(self.graph)`；`Node` 与 `Flow` 均禁止 pickle（`__reduce__` 抛 `TypeError`）。
- **静态类型提示**：类型检查期 `Node.__call__` / `Flow.__call__` 声明为仅关键字参数（`**kwargs`），运行期保留 `*args` 以输出友好 `TypeError`；`>>`、`|` 等算符接受 `Sequence[object]` / `Mapping[Any, object]` 以支持异构 `[a, b] >> c` 通过 `mypy --strict`。

```python
from __future__ import annotations

from typing import Annotated
from pydantic import BaseModel, Field
from streamlet import Flow, node
from streamlet.plugins import FlowGraph

class User(BaseModel):
    name: str
    age: int

@node(tags="cpu")
def normalize(user: User, prefix: str = "v2") -> User:
    return User(name=f"{prefix}:{user.name}", age=user.age)

@node
def check_age(user: User) -> Annotated[int, Field(gt=0)]:
    return user.age

# 空绑定返回 self；step(k=v) 为唯一声明式绑定入口
assert normalize() is normalize
flow: Flow[int] = normalize(prefix="prod") >> check_age
assert isinstance(flow.graph, FlowGraph)
assert "flowchart TD" in flow.to_mermaid()
# ValidationMiddleware 自动执行 dict -> BaseModel 转换
assert flow.run({"name": "Alice", "age": "30"}) == 30
# 单 Node 可直接执行
assert normalize.run(user={"name": "Bob", "age": 25}) == User(name="v2:Bob", age=25)
```

## 4. 三规则装配与 DSL 组合子

### 4.1 三规则参数解析

节点或子图入口的每个非可变参数（忽略 `*args` / `**kwargs`）按以下固定优先级解析：

1. **Rule 1 — 显式绑定 `step(k=v)`**：优先绑定，并可**覆盖**该参数上的 `Depends(...)`。
2. **Rule 2 — 显式依赖 `Annotated[T, Depends(upstream_node)]`**：
   - `Depends` 为冻结数据类（`eq=False`，基于对象身份相等与哈希，确保在 `Annotated` 与 `lru_cache` 中安全可用），目标校验在装配编译期完成（非 `@node` 报 `WiringError`）。
   - `upstream_node` 必须位于外层可达 DAG 上游：保证路径注入缓存结果；条件分支路径**必须**为参数提供默认值（分支未命中时回退默认值）；缺失、下游、跨分支、歧义（同一节点对象多次执行）或引用封闭作用域（`safe` / `loop` / `map` 内部产出的节点，或 `fallback` 引用自身 `primary` 内部节点）均抛出 `WiringError`。
   - **二阶段外层解析**：为匹配 Python 求值顺序（例如 `ext >> safe(inner)` 先求值右侧），子图编译期会记录 `UnresolvedDepends` 并在外层 `>>` 组合时尝试解析；若在 `.run()` / `.arun()` / `engine.run()` / `engine.arun()` 或动态子流返回边界仍未解析，则在第 0 步执行前抛出 `WiringError`。
   - 必须置于最外层 `Annotated[...]`（如 `Annotated[T | None, Depends(up)]`）；嵌套在 `Union` 或容器内的 `Depends` 会报 `WiringError`；可与 Pydantic `Field(...)` 任意顺序共存。
3. **Rule 3 — 紧邻上游管道 `>>` 与入口提升**：
   - **入口提升**：位于流入口且无上游管道时，剩余参数按种类顺序提升至 `Flow.__signature__`（同一参数名跨并行分支若默认值冲突抛 `WiringError`；任一无默认值则保持必填）。
   - **单值管道 `A >> B`**：剩余 `1` 个必填参数时注入；`0` 个必填且 `1` 个可选参数时注入（若上游标注为 `None` / `type(None)` 则**跳过**注入，保留下游默认值）；`0` 个必填且非单可选时放行；`>= 2` 个必填参数抛出 `WiringError`。
   - **并行管道 `[b1, ..., bk] >> C`**：优先级为 **位置解包**（`k` 个必填参数，或 `0` 个必填且 `k` 个可选参数，按位置依次注入）> **容器形态聚合**（单目标参数为 `list` / `Sequence` / `MutableSequence` / `Iterable` / `Collection` 时聚合为 `list`；为裸 `tuple` / `tuple[T, ...]`、未标注/`Any`/`object` 时接受任意元数聚合为 `tuple`，固定长度 `tuple[T1, ..., Tn]` 仅在 `n == k` 时匹配，元数不匹配抛 `WiringError`，`tuple[()]` 仅匹配 `k == 0`）> **`0` 个必填放行**；其余情形抛 `WiringError`。
   - **终端 `[a, b]`**：直接作为流输出时**始终返回 `tuple`**（如需 `list`，接入接收 `list[T]`/`Sequence[T]` 的下游节点自动转换）。

### 4.2 DSL 算符与组合子

```signature
@overload
def safe(step: Node[Any, R]) -> Flow[Result[R]]: ...
@overload
def safe(step: Flow[OutT]) -> Flow[Result[OutT]]: ...
@overload
def safe(step: Sequence[object]) -> Flow[Result[Any]]: ...
def loop(
    step: Node[Any, Any] | Flow[Any] | Sequence[object],
    *,
    until: Callable[[Any], Any] | Node[Any, Any] | Flow[Any] | None = None,
    max_steps: int = 100,
) -> Flow[Any]: ...
```

| 语法 | 语义与关键契约 |
|------|---------------|
| `a >> b` | 顺序连接；复用 `Flow` 时深克隆顶点 ID，可重复组合 |
| `[a, b]` | 静态并行扇出；并发执行并 fail-fast 取消 sibling（`asyncio.CancelledError` 等）；终端恒返回 `tuple`；对嵌套 `ArtifactRef` 做递归物化 |
| `[step, ...]` | 动态序列映射；拒绝 `str`/`bytes`/`bytearray`/`Mapping` 与非可迭代对象（运行期抛 `WiringError`）；每元素独立并发执行；**不受 `Engine.max_steps` 计数限制**（超过 10,000 项不会触发 `MaxStepsError`）；仅支持 `[step, ...]` 形态，空列表或错误省略号位置抛 `WiringError` |
| `a >> {k: b, ...: d}` | 条件路由；支持 `None` 键，`...` 为默认分支；键不可哈希或未命中且无默认分支时抛出 `WiringError`；未选中分支发出 `TaskStatus.SKIPPED`；路由后清空外层 `frame_inputs` 以防止外层入参泄漏进内部分支 |
| `primary \| fallback` | 异常回退（详见 4.3）；未进入 `fallback`（主路径成功或异常类型不匹配）时发出 `TaskStatus.SKIPPED`；Python 运算符优先级下 `a >> b \| c` 解析为 **`(a >> b) \| c`** |
| `safe(step)` | 故障隔离，返回 `Flow[Result[OutT]]`；内部对终端 `TaskVertex` 使用单次 `store.put`（将 `ArtifactRef` 物化后装入 `Result.value`）；`store.put` 位于 `try/except` 之外；`WiringError`、`MaxStepsError` 与非 `Exception` 的 `BaseException` **立即透传** |
| `step * n` / `loop(...)` | 有界 do-while 循环（`n >= 1`，`max_steps >= 1` 严格正整数）：`step * n` 等价于 `loop(step, max_steps=n)`。每轮体执行**后**求值 `until`（支持同步/异步可调用、`Node` 或 `Flow`，后两者经统一 4 槽位执行并共享 `_StepCounter` 与 `run_id`）；到达 `max_steps` 时若 `until is None` 返回末轮输出，若 `until is not None` 仍为假值则抛出 `MaxStepsError`。结转值绑定到唯一剩余入口参数（或 0 必填纯重复），其余已绑定/`Depends` 参数每轮只读复用；`Engine.max_steps`（默认 `10_000`）**仅计数 `loop` 迭代与动态子流展开** |
| `-> Flow[OutT]` | 动态子流：返回 `Flow` 实例（不得含未绑定必填入口参数，否则抛 `WiringError`），运行时在独立空白激活帧中执行。`ValidationMiddleware` 在 `task.is_subflow` 为 `True` 时跳过输出值校验（仅非 `Flow` 返回值抛 `NodeValidationError(phase="output")`），`OutT` 作为 `store.put(..., type_hint=OutT)` 传入；展开次数计入 `Engine.max_steps` |

> 说明：因 Python `list` 不重载运算符，并行重复请写 `loop([a, b], max_steps=3)` 而非 `[a, b] * 3`；与 `>>`、`safe` 组合时按需加括号，如 `(src >> [a, b]) >> sink` 或 `safe([a, b])`。

### 4.3 回退（`|`）、容器封装与边界规则

- **统一回退默认值规则**：
  - `FallbackVertex` 在外层边界一次性编译 `entry_bindings` 并一次性解析 `shared_inputs`（对 `ArtifactRef` 仅执行一次 `store.get` 解引用，同时供给 `primary` 与 `fallback`）。
  - 显式传入的运行时值（管道、`step(k=v)`、`Depends`、`.run(k=v)` 含显式 `x=None`）同时传给 `primary` 与 `fallback`。
  - 未传入的可选参数**始终保留 `fallback` 自身的默认值**（例如 `call_openai(model="gpt-4o") | call_ollama(model="llama3")` 与 `fail_def(x=10) | fb_def(x=99)` 分别保留 `"llama3"` 和 `99`）；**仅当 `fallback` 缺少默认值而 `primary` 有默认值时**才回退使用 `primary` 的默认值（例如 `fail_def(x=10) | fb_req(x: int)` 收到 `10`）。
- **异常参数 `err` 匹配与边界**：
  - `fallback` 最多声明 **1 个**异常类型参数，仅识别 `issubclass(T, Exception)` 及其与 `None` 的联合（如 `ValueError`、`ValueError | TypeError`、`ValueError | None = None`）。**`err: BaseException` 不会被识别为异常参数**，而是按普通数据参数装配。
  - 若 `primary` 因重试耗尽抛出 `RetryExhaustedError`，`|` 会同时检查 `isinstance(exc, E)` 与 `exc.last_exception is not None and isinstance(exc.last_exception, E)`，并将匹配的异常对象注入 `err`。
  - `WiringError`、`MaxStepsError` 以及非 `Exception` 的 `BaseException` 总是立即向上传播，不会被 `|` 或 `safe()` 捕获。
- **容器封装边界（`ScopeVertex` / `LoopVertex`）**：
  - `safe(...)`（`ScopeVertex`）与非管道 `loop(...)`（`LoopVertex`）封装内部子图并清空 `fallback_primary_entry`，使其默认值与独立运行该子流保持一致：例如 `fail_def(x=10) | safe(fail_mid(x=50) | fb_req)` 返回 `Result(ok=True, value=50, ...)`，`fail_def(x=10) | loop(fail_mid(x=50) | fb_req, max_steps=1)` 返回 `50`。
  - 内部嵌套的 `safe` / `loop` / `scope` / `map` 仍会透传外层 `fallback_error` 上下文，因此内层异常参数 `err` 可正确接收外层回退异常。
- **Python 急切求值边界**：
  - `boom | loop(rec_req)`（其中 `rec_req` 含两个必填参数 `(x: int, err: ValueError)`）：Python 会先求值 `loop(rec_req)`，因缺少 `fallback` 上下文看到 2 个必填参数而立即抛出 `WiringError`（仅含 1 个异常参数的 `rec_req(err: ValueError)` 则可正常运行）；改写为可选异常参数 `err: ValueError | None = None`（即 `boom | loop(rec_opt, max_steps=1)`）也可正常运行。
  - `seed >> loop([inc(x), dec_y(y)] >> sum_pair, max_steps=2)`（分支含不同名的必填参数 `x` 与 `y`）：Python 会先独立求值 `loop(...)`（此时无上游管道上下文，看到 2 个必填参数 `['x', 'y']`）并立即抛出 `WiringError`；请让各分支共享同名参数（如 `[inc(x), dec(x)]`）、给额外分支参数提供默认值（如 `[inc(x), dec_y(y=0)]`），或先封装为 `@node` / 子流再传入 `loop(...)`。
  - `boom | safe([fb_err_ve_item | fb_item_def, ...])`：Python 会先求值 `safe([...])`，使内部 `[..., ...]` 在缺少 `fallback` 上下文下看到 2 个必填参数而抛 `WiringError`；改用原始列表形式 `boom | [fb_err_ve_item | fb_item_def, ...]` 则可由 `FallbackVertex` 统一编译并注入 `err`。

```python
from __future__ import annotations

from typing import Annotated
from pydantic import TypeAdapter
from streamlet import Depends, Flow, Result, RetryPolicy, WiringError, loop, node, safe

@node
def fetch(x: int) -> int:
    return x + 1

@node
def double(x: int) -> int:
    return x * 2

@node
def combine(a: int, b: int, seed: Annotated[int, Depends(fetch)]) -> int:
    return a + b + seed

@node
def add_one(x: int) -> int:
    return x + 1

@node
def route_kind(v: int) -> str | None:
    return "pos" if v > 0 else (None if v == 0 else "neg")

@node
def pos_branch() -> str:
    return "positive"

@node
def none_branch() -> str:
    return "zero"

@node
def other_branch() -> str:
    return "negative"

# 1. Depends + 并行位置解包 + 终端 tuple
assert (fetch >> [double, add_one] >> combine).run(2) == (6 + 4 + 3)
assert (fetch >> [double, add_one]).run(2) == (6, 4)

# 2. 动态映射 [step, ...] 与条件路由（含 None 键）
@node
def split_nums(s: str) -> list[int]:
    return [int(p) for p in s.split(",")]

assert (split_nums >> [double, ...]).run("1,2,3") == [2, 4, 6]
router = route_kind >> {"pos": pos_branch, None: none_branch, ...: other_branch}
assert (router.run(1), router.run(0), router.run(-1)) == ("positive", "zero", "negative")

# 3. 统一回退默认规则、RetryExhaustedError.last_exception 解包与容器封装
@node
def call_openai(prompt: str, model: str = "gpt-4o") -> str:
    raise RuntimeError(f"openai down ({model})")

@node
def call_ollama(prompt: str, model: str = "llama3") -> str:
    return f"{model}:{prompt}"

assert (call_openai(model="gpt-4o") | call_ollama).run("hi") == "llama3:hi"

@node(retry=RetryPolicy(max_attempts=2, initial_delay=0.0))
def flaky_conn(x: int) -> int:
    raise ConnectionError(f"net:{x}")

@node
def recover_conn(x: int, err: ConnectionError) -> int:
    assert isinstance(err, ConnectionError)
    return x + 100

assert (flaky_conn | recover_conn).run(5) == 105

@node
def fail_def(x: int = 10) -> int:
    raise ValueError("outer")

@node
def fail_mid(x: int = 50) -> int:
    raise ValueError("inner")

@node
def fb_req(x: int) -> int:
    return x

assert (fail_def | fb_req).run() == 10
assert (fail_def | safe(fail_mid | fb_req)).run() == Result(
    ok=True, value=50, error=None, node_name="fail_mid|fb_req"
)
assert (fail_def | loop(fail_mid | fb_req, max_steps=1)).run() == 50

# 4. loop do-while 与 safe() + Result JSON 安全往返
assert loop(add_one, until=lambda v: v >= 5, max_steps=10).run(1) == 5
assert (add_one * 3).run(1) == 4

@node
def boom(x: int) -> int:
    raise KeyError(f"missing:{x}")

res = safe(boom).run(7)
assert not res.ok and isinstance(res.error, KeyError)
ta = TypeAdapter(Result[int])
restored = ta.validate_json(ta.dump_json(res))
assert not restored.ok and isinstance(restored.error, KeyError)

# 5. 动态子流与二阶段 Depends 校验
@node
def make_sub(k: int) -> Flow[int]:
    return fetch(x=k) >> add_one

assert make_sub.run(1) == 3

try:
    _ = safe(combine).run(1, 2)
    raise AssertionError("expected WiringError")
except WiringError:
    pass
```

## 5. `Depends`、`Result[T]` 与 `RetryPolicy`

```signature
@dataclass(frozen=True, eq=False)
class Depends:
    node: Any

@dataclass(frozen=True)
class Result(Generic[T]):
    ok: bool
    value: T | None = None
    error: Exception | None = None
    node_name: str | None = None
    def unwrap(self) -> T: ...

@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    initial_delay: float = 0.5
    backoff: float = 2.0
    max_delay: float = 60.0
    jitter: float = 0.0
    retry_on: tuple[type[Exception], ...] = (Exception,)
    def should_retry(self, exc: BaseException) -> bool: ...
    def build_wait(self) -> wait_base: ...
    def build_retry(self) -> retry_base: ...
```

- **`Depends`**：`eq=False` 身份哈希，用于在 `Annotated[T, Depends(upstream)]` 中引用 `@node` 实例；构造时不执行 `isinstance` 检查，统一在 `wiring.py` 编译期验证。
- **`Result[T]`**：
  - `unwrap()` 在 `ok=True` 时返回 `value`，否则重抛 `error`（若 `error is None` 则抛 `RuntimeError`）。
  - JSON 往返采用安全白名单（仅检索 `streamlet.exceptions` 与 `builtins`，**绝不做动态 `importlib` 导入**）：无法无损还原的异常（如自定义异常或需要结构化上下文的 `NodeValidationError`）会**有损降级**为 `RuntimeError("<Type>: <msg>")`。
  - `Result[T]` 自身声明 `__pydantic_config__ = ConfigDict(arbitrary_types_allowed=True, revalidate_instances="always")`，因此 `Result[T]`、`list[Result[T]]` 以及新建或从 dict 校验的外层 `BaseModel` / `dataclass` 字段均会校验内部 `Result.value`；已实例化的外层 `BaseModel` / `dataclass` 实例仍遵循外层类自身的 `revalidate_instances` 配置。
- **`RetryPolicy`（基于 `tenacity>=9.0.0`）**：
  - `max_attempts` 为**总尝试次数**（严格整数 `>= 1`，拒绝 `bool`）；`max_attempts == 1` 时直接重抛原始异常；`max_attempts > 1` 耗尽后抛出 `RetryExhaustedError(..., attempts=max_attempts, last_exception=exc) from exc`。
  - `initial_delay`、`max_delay`、`jitter` 须为有限非负实数，`backoff` 须为有限实数且 `>= 1.0`（均拒绝 `bool`/`NaN`/`Inf`）；`retry_on` 须为非空 `Exception` 子类元组。
  - `should_retry(exc)` 拒绝对非 `Exception` 的 `BaseException`（如 `CancelledError`）或 `getattr(exc, "retryable", None) is False` 的异常重试；否则按 `isinstance(exc, self.retry_on)` 判定。
  - `build_wait()` 对 `max_delay == 0.0` 或（`initial_delay == 0.0` 且 `jitter == 0.0`）短路返回 `wait_none()`（规避 Tenacity 9.2.1 `wait_exponential(multiplier=0.0)` 在大尝试次数下的溢出行为）；当 `initial_delay == 0.0`、`jitter > 0.0` 且 `max_delay > 0.0` 时返回 `_CappedWait(wait_random(0, jitter), max_delay)`。其余情况 `backoff == 1.0` 使用 `wait_fixed`，否则使用 `wait_exponential`，并在 `jitter > 0` 时以 `_CappedWait(wait_combine(..., wait_random(0, jitter)), max_delay)` 严格封顶（不使用已弃用的 `wait_exponential_jitter(initial=...)`）。

## 6. `Engine` 与扩展 SPI（`streamlet.plugins`）

### 6.1 `Engine`

```signature
class Engine:
    extensions: dict[str, Any]

    def __init__(
        self,
        *,
        workers: Sequence[Worker] | None = None,
        default_worker: Worker | None = None,
        store: ArtifactStore | None = None,
        middlewares: Sequence[TaskMiddleware] | None = None,
        observers: Sequence[Observer] | None = None,
        plugins: Sequence[StreamletPlugin] | None = None,
        use_defaults: bool = True,
        strict_tags: bool = False,
        max_steps: int = 10_000,
    ) -> None: ...

    @property
    def workers(self) -> tuple[Worker, ...]: ...
    @property
    def default_worker(self) -> Worker: ...
    @property
    def store(self) -> ArtifactStore: ...
    @property
    def middlewares(self) -> tuple[TaskMiddleware, ...]: ...
    @property
    def observers(self) -> tuple[Observer, ...]: ...
    @property
    def plugins(self) -> tuple[StreamletPlugin, ...]: ...
    @property
    def strict_tags(self) -> bool: ...
    @property
    def max_steps(self) -> int: ...

    def register_plugin(self, plugin: StreamletPlugin) -> None: ...
    def add_worker(self, worker: Worker, tags: Iterable[str] | str | None = None) -> None: ...
    def set_store(self, store: ArtifactStore) -> None: ...
    def add_middleware(self, middleware: TaskMiddleware) -> None: ...
    def add_observer(self, observer: Observer) -> None: ...
    def run(self, target: Flow[Any] | Node[Any, Any], *args: Any, **kwargs: Any) -> Any: ...
    async def arun(self, target: Flow[Any] | Node[Any, Any], *args: Any, **kwargs: Any) -> Any: ...
```

- **Worker 标签路由**：`add_worker(worker, tags=None)` 在 `tags is None` 时读取 `worker.tags`，传入 `tags` 时覆盖以适配无内置 `tags` 的第三方 Worker（生效标签集合不得为空，否则抛 `ValueError`）。**无标签任务（`not task.tags`）总是路由至 `default_worker`**；有标签任务匹配 `task.tags <= worker_tags` 且优先选择额外标签最少者（`len(worker_tags) - len(task.tags)` 最小，平局按注册序）。无匹配时 `strict_tags=True` 抛 `WiringError`，否则回退至 `default_worker`。
- **Observer 隔离与双取消安全**：`Observer` 钩子抛出 `Exception` 会记录异常日志并继续调用后续观察者；`on_flow_end` 在任务取消路径上会暂存 `asyncio.CancelledError`，确保所有观察者收尾完成后再重抛（绝不吞掉 `KeyboardInterrupt`/`SystemExit`）。
- **同步运行保护**：在运行中的事件循环内调用 `engine.run(...)` 抛出 `RuntimeError` 并提示 `await engine.arun(...)`。

### 6.2 `streamlet.plugins` DTO 与枚举

```signature
class TaskStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    RETRYING = "retrying"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"

NextTaskCall: TypeAlias = Callable[[TaskSpec, tuple[Any, ...], dict[str, Any], TaskContext], Awaitable[Any]]
```

| 类型 | 字段（均为 `@dataclass(frozen=True)`） |
|------|--------------------------------------|
| `ArtifactRef` | `uri: str`、`metadata: dict[str, Any] = {}`（浅冻结，发布后请勿原地修改 `metadata`） |
| `GraphNode` | `id: str`、`name: str`、`kind: Literal["task", "scope", "parallel", "map", "loop", "fallback", "subflow"]`、`tags: frozenset[str] = frozenset()`、`retry: RetryPolicy \| None = None`、`timeout: float \| None = None`、`parent_id: str \| None = None`、`try_mode: bool = False` |
| `GraphEdge` | `source: str`、`target: str`、`kind: Literal["next", "route", "default", "loop", "fallback", "depends"] = "next"`、`label: str \| None = None` |
| `FlowGraph` | `name: str \| None`、`entry_id: str`、`output_ids: tuple[str, ...]`、`nodes: tuple[GraphNode, ...]`、`edges: tuple[GraphEdge, ...]`（深度不可变） |
| `TaskSpec` | `id: str`、`name: str`、`fn: Callable[..., Any]`、`kind: Literal["sync", "async"]`、`signature: inspect.Signature`、`output_type: Any = Any`、`tags: frozenset[str] = frozenset()`、`retry: RetryPolicy \| None = None`、`timeout: float \| None = None`、`is_subflow: bool = False` |
| `TaskEvent` | `run_id: str`、`task_id: str`、`node_name: str`、`status: TaskStatus`、`tags: frozenset[str] = frozenset()`、`attempt: int = 1`、`duration_ms: float = 0.0`、`error: str \| None = None`、`item_index: int \| None = None`、`iteration: int \| None = None` |
| `TaskContext` | `run_id: str`、`task_id: str`、`store: ArtifactStore`、`attempt: int = 1`、`cancel_event: threading.Event \| None = None`（严格**每任务独立**，禁止跨并发任务共享）、`metadata: dict[str, Any] = {}`、`item_index: int \| None = None`、`iteration: int \| None = None`、`emit: Callable[[TaskEvent], Awaitable[None]] \| None = None`、`record_attempt: Callable[[int], None] \| None = None` |

### 6.3 协议与内置实现

```signature
@runtime_checkable
class ArtifactStore(Protocol):
    async def put(self, value: Any, *, run_id: str, key: str, type_hint: Any = Any) -> Any: ...
    async def get(self, ref_or_value: Any, *, type_hint: Any = Any) -> Any: ...

@runtime_checkable
class Worker(Protocol):
    @property
    def tags(self) -> frozenset[str]: ...
    async def execute(self, task: TaskSpec, args: tuple[Any, ...], kwargs: dict[str, Any], ctx: TaskContext) -> Any: ...

@runtime_checkable
class TaskMiddleware(Protocol):
    async def __call__(self, call_next: NextTaskCall, task: TaskSpec, args: tuple[Any, ...], kwargs: dict[str, Any], ctx: TaskContext) -> Any: ...

@runtime_checkable
class Observer(Protocol):
    def on_flow_start(self, run_id: str, graph: FlowGraph) -> Any: ...
    def on_task_event(self, event: TaskEvent) -> Any: ...
    def on_flow_end(self, run_id: str, graph: FlowGraph, error: BaseException | None = None) -> Any: ...

@runtime_checkable
class StreamletPlugin(Protocol):
    def init_engine(self, engine: Engine) -> None: ...

class InMemoryStore: ...
class LocalWorker:
    def __init__(self, tags: Iterable[str] | str | None = None) -> None: ...
class ValidationMiddleware: ...
class TimeoutMiddleware: ...
class RetryMiddleware: ...
class LoggingPlugin:
    def __init__(self, logger_name: str = "streamlet", level: int = logging.INFO) -> None: ...
def render_mermaid(graph: FlowGraph) -> str: ...
```

- **`InMemoryStore`**：默认内存存储，直接传递普通值；`put(ArtifactRef)` 原样返回引用，仅 `get(ArtifactRef)` 抛 `TypeError`。
- **`LocalWorker`**：异步任务直接 `await`；无超时且无 `cancel_event` 的同步任务使用 `asyncio.to_thread`（不冗余复制上下文），否则使用守护线程 `threading.Thread(daemon=True)` + `contextvars.copy_context().run` + 协同 `cancel_event`。同步节点若返回 awaitable，立即关闭协程并抛出 `retryable = False` 的 `TypeError`。
- **`TimeoutMiddleware`**：Python 3.11+ 使用 `asyncio.timeout` + `cm.expired()`，Python 3.10 回退路径仅在自身计时器取消任务时抛 `NodeTimeoutError`，外部取消原样传播 `CancelledError`；调用方传入的 `ctx.cancel_event` 仅在自身超时或被外部取消时置位（不会因内层 `NodeTimeoutError` 误置位，正常返回保持未置位），而由 `TimeoutMiddleware` 自建的 `cancel_event`（`owns_cancel_event=True`）会在 `finally:` 中即使正常退出也置位。
- **`RetryMiddleware`**：基于 Tenacity 9 的 `AsyncRetrying`，通过 `ctx.record_attempt(n)` 与 `await ctx.emit(event)` 上报尝试次数与 `TaskStatus.RETRYING` 事件，并在重试谓词与退避休眠前后检查 `cancel_event`。
- **`ValidationMiddleware`**：通过 `build_type_adapter` 校验输入（应用默认值后校验）与输出，失败分别抛 `NodeValidationError(phase="input" | "output")`；动态子流与 `ArtifactRef` 返回值跳过急切输出校验。
- **`LoggingPlugin`**：同时满足 `Observer` 与 `StreamletPlugin`（`init_engine` 调用 `engine.add_observer(self)` 且不保留 `engine` 引用）。
- **`render_mermaid(graph)`**：将只读 `FlowGraph` 渲染为 Mermaid `flowchart TD` 文本，支持嵌套 `subgraph`、子流双边框节点、标签转义与 `depends` / `loop` / `fallback` 虚线边。

```python
from __future__ import annotations

import logging
from typing import Any
from streamlet import Engine, node
from streamlet.plugins import (
    ArtifactRef,
    FlowGraph,
    LoggingPlugin,
    NextTaskCall,
    Observer,
    TaskContext,
    TaskEvent,
    TaskSpec,
    TaskStatus,
    render_mermaid,
)

class KeyedRefStore:
    def __init__(self) -> None:
        self.blobs: dict[str, Any] = {}
        self.keys: list[str] = []

    async def put(self, value: Any, *, run_id: str, key: str, type_hint: Any = Any) -> ArtifactRef:
        del type_hint
        assert key not in self.keys, f"SSA key collision: {key}"
        self.keys.append(key)
        uri = f"mem://{run_id}/{key}"
        self.blobs[uri] = value
        return ArtifactRef(uri=uri)

    async def get(self, ref_or_value: Any, *, type_hint: Any = Any) -> Any:
        del type_hint
        return self.blobs[ref_or_value.uri] if isinstance(ref_or_value, ArtifactRef) else ref_or_value

class TagWorker:
    def __init__(self, label: str, tags: set[str]) -> None:
        self.label = label
        self._tags = frozenset(tags)

    @property
    def tags(self) -> frozenset[str]:
        return self._tags

    async def execute(self, task: TaskSpec, args: tuple[Any, ...], kwargs: dict[str, Any], ctx: TaskContext) -> Any:
        del ctx
        return f"[{self.label}] {task.fn(*args, **kwargs)}"

class TracePlugin:
    def init_engine(self, engine: Engine) -> None:
        events: list[TaskEvent] = []
        engine.extensions["trace_events"] = events

        class _Observer(Observer):
            def on_flow_start(self, run_id: str, graph: FlowGraph) -> None:
                assert "flowchart TD" in render_mermaid(graph)
                del run_id

            def on_task_event(self, event: TaskEvent) -> None:
                events.append(event)

        async def _mw(
            call_next: NextTaskCall,
            task: TaskSpec,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            ctx: TaskContext,
        ) -> Any:
            return await call_next(task, args, kwargs, ctx)

        engine.add_middleware(_mw)
        engine.add_observer(_Observer())

@node
def clean(text: str) -> str:
    return text.strip().upper()

@node(tags={"gpu", "cuda12"})
def embed(text: str) -> str:
    return f"vec({text})"

store = KeyedRefStore()
engine = Engine(
    store=store,
    workers=[TagWorker("cluster", {"gpu", "cuda12", "h100"}), TagWorker("exact", {"gpu", "cuda12"})],
    plugins=[TracePlugin(), LoggingPlugin(level=logging.WARNING)],
    strict_tags=True,
)
out = engine.run(clean >> embed, "  hi ")
# 单任务终端输出保留 ArtifactRef 零拷贝透传，可通过 store.get(...) 解引用
assert isinstance(out, ArtifactRef) and store.blobs[out.uri] == "[exact] vec(HI)"
assert len(store.keys) == 2 and store.keys[0] != store.keys[1]
assert any(e.node_name == "embed" and e.status == TaskStatus.COMPLETED for e in engine.extensions["trace_events"])

# use_defaults=False 跳过默认 Pydantic 校验与 retry/timeout 中间件
@node
def needs_int(x: int) -> int:
    return x

assert Engine(use_defaults=False).run(needs_int, "not-an-int") == "not-an-int"
```

## 7. 异常体系（6 个类）

全部异常均继承自 `StreamletError`（默认 `retryable = False`），并实现 `__reduce__` 以支持 `pickle.dumps`/`loads` 与 `copy.deepcopy` 完整保留字段。

| 异常 | 继承关系 | 特有构造参数 / 属性 | 触发时机 |
|------|---------|-------------------|---------|
| `StreamletError` | `Exception` | `message: str`, `node_name: str \| None = None`, `*, context: Mapping[str, Any] \| None = None`；类属性 `retryable: bool = False` | 全部框架异常基类 |
| `WiringError` | `StreamletError` | 同 `StreamletError` | 构建期/路由期装配错误、未知 `step(k=v)` 键、缺失 `strict_tags` Worker、不可哈希/未命中路由键 |
| `NodeValidationError` | `StreamletError` | `*, phase: Literal["input", "output"] = "input"`, `validation_error: Any = None`（及基类字段） | 节点输入/输出 Pydantic 校验失败或动态子流未返回 `Flow` |
| `NodeTimeoutError` | `StreamletError`, `TimeoutError` | `timeout_seconds: float \| None = None`（及基类字段） | 节点执行总预算耗尽（可按 `StreamletError` 或内置 `TimeoutError` 捕获；用户自身抛出的 `TimeoutError` 原样透传） |
| `RetryExhaustedError` | `StreamletError` | `attempts: int \| None = None`, `last_exception: Exception \| None = None`（及基类字段） | 重试次数（`max_attempts > 1`）耗尽 |
| `MaxStepsError` | `StreamletError` | `steps: int \| None = None`, `max_steps: int \| None = None`（及基类字段） | `loop` 耗尽 `max_steps` 且 `until` 仍为假值，或 `Engine.max_steps` 越界 |

```python
import pickle
from streamlet import (
    MaxStepsError,
    NodeTimeoutError,
    NodeValidationError,
    RetryExhaustedError,
    StreamletError,
    WiringError,
)

timeout_err = NodeTimeoutError("boom", node_name="n", timeout_seconds=1.5, context={"k": "v"})
assert isinstance(timeout_err, StreamletError) and isinstance(timeout_err, TimeoutError)
rt_timeout = pickle.loads(pickle.dumps(timeout_err))
assert rt_timeout.timeout_seconds == 1.5 and rt_timeout.node_name == "n" and rt_timeout.context == {"k": "v"}

val_err = NodeValidationError("bad", phase="output", node_name="n")
rt_val = pickle.loads(pickle.dumps(val_err))
assert rt_val.phase == "output" and rt_val.retryable is False

for err in (
    WiringError("w", node_name="n"),
    RetryExhaustedError("r", node_name="n", attempts=3, last_exception=ValueError("x")),
    MaxStepsError("m", node_name="n", steps=5, max_steps=4),
):
    restored = pickle.loads(pickle.dumps(err))
    assert type(restored) is type(err) and restored.node_name == "n"
```
