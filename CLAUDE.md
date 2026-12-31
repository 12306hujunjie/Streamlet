# CLAUDE.md

Streamlet v3（通用 Python 并发韧性流水线）仓库架构与开发指南。核心架构不变量以 [docs/核心架构设计文档.md](docs/核心架构设计文档.md) 为准，公开 API 以 [docs/API参考.md](docs/API参考.md) 为准，插件开发以 [docs/插件开发指南.md](docs/插件开发指南.md) 为准。

## 验证命令与质量门禁（`uv + hatchling`）

```bash
uv lock --check && uv sync --group dev
uv run --frozen ruff check src/ tests/
uv run --frozen ruff format --check src/ tests/
uv run --frozen mypy --strict src/streamlet/ tests/typecheck/
uv run --frozen mypy --strict --python-version 3.10 src/streamlet/ tests/typecheck/
uv run --frozen bandit -r src/ -q
uv run --frozen pytest --cov=streamlet --cov-branch --cov-report=term-missing
uv run --frozen --no-dev --isolated python -W error -c "import streamlet; assert len(streamlet.__all__) == 17; print(streamlet.__version__)"
uv build                                          # 验证打包（提交前清理 dist/）
```

- 覆盖率门禁以 `pyproject.toml` 为唯一配置源（`[tool.coverage.run] branch = true`、`[tool.coverage.report] fail_under = 95`、`precision = 2`）。
- `mypy` 为 `strict = true`、`warn_unreachable = true`；`ruff` 采用 Google docstring 规范（行宽 88、双引号、mccabe `max-complexity = 15`，0 `# noqa`），`tests/` 下豁免 `D`/`F403`/`F405`/`B011`/`C901`。
- `bandit -r src/ -q` 须保持 0 告警、0 `# nosec`；`src/` 下零直接 `asyncio`、`pydantic_core`、`typing_extensions`、`<locals>`、`__tracebackhide__`、`# type: ignore`、`print(` 引用（全部并发/取消通过 `anyio`）。
- `.pre-commit-config.yaml` 中所有质量门禁均经由 `repo: local` + `uv run --frozen ...` 执行；CI 工作流 `.github/workflows/test.yml` 覆盖 Python `3.10`–`3.14`。

## 核心架构红线

1. **顶层导出精确 17 个**：`streamlet.__all__` 锁定为：
   - 核心编排与运行（6）：`node`、`Node`、`Flow`、`Runtime`、`RetryPolicy`、`ErrorRecord`
   - 流程组合器（4）：`parallel`、`each`、`route`、`loop`
   - 运行期上下文与状态（2）：`current_context`、`RunState`
   - 核心异常（5）：`StreamletError`、`FlowDefinitionError`、`InputValidationError`、`OutputValidationError`、`RoutingError`
2. **4 个内置轻量核心依赖（严禁自造轮子）**：
   - `anyio>=4.4.0`（结构化并发 `create_task_group` / `CapacityLimiter`、统一超时 `CancelScope(deadline=...)`、同步线程桥 `to_thread.run_sync(..., abandon_on_cancel=True)` 与 `from_thread.run(...)`，兼容 `asyncio` / `trio`）；
   - `pydantic>=2.11.7,<3`（内置开箱输入/输出校验，支持 `OutputValidationError` 自愈重试、单参数 `TYPE_CHECKING` 前向引用降级与惰性 `TypeAdapter` 线缆反序列化，可替换或通过 `Runtime(validate=False)` / `rt.override(validate=False)` / `metadata={"validate": False}` 关闭）；
   - `immutables>=0.21`（不可变 HAMT `Map`，`freeze_mapping` 对已冻结 `FrozenMap` 做 O(1) 直接返回短路，保留用户 `list`/`set`/`bytearray` 原类型）；
   - `cloudpickle>=3.0.0`（跨进程序列化闭包、`lambda`、`__main__` 与 `@node`）。
   - 不引入 `tenacity`、`frozendict`、`attrs`、`structlog`、`opentelemetry-api`。
3. **严格无环 43 文件反转分层 DAG（5 顶层公开核心 + 8 文件纯净 `nodes/` 包 + 6 个 1 对 1 对称扩展包 25 文件 + 5 私有底层积木，含 `TYPE_CHECKING`、函数内局部导入与根 `__init__` 零回边）**：
   `L0: exceptions -> L1a: _helpers -> L1b: spec -> L2a: (_validation, serializers/{protocol, cloudpickle, json}, storage/{protocol, memory}, events/protocol) -> L2b: (events/{memory, tracker, logging}, serializers/__init__, storage/__init__, _context) -> L2c: (events/__init__, _session) -> L3: _concurrency -> L4: nodes/{base -> {node, parallel, each, route, loop} -> tree -> __init__} -> L4e: flow -> L5: executors/{protocol, local -> __init__} -> L6: plugins/{protocol, fallback, validation, timeout, retry, checkpoint -> __init__} -> L7: runners/{protocol -> local -> __init__} -> L8: runtime -> L9: __init__`。
4. **6 个纯正交控制流节点 + 零编译期运行 + `Node(fallback=...)` + `ctx.state`**：
   - 全库只保留 6 个不可再简的纯控制流节点：`Node`（支持 `.with_name(...)`、`.with_options(...)`、`.with_fallback(...)`，暴露 `.fn`/`.name`/`.tags`/`.retry`/`.timeout`/`.metadata`/`.fallback` 属性面，只读函数定位 `spec.ref`，`hash_tokens()` 剥离运维调优参数 `timeout`/`retry`/`tags`）、`Sequence`（合并入 `nodes/base.py`，唯一运算符 `>>`，零全局 `_SEQUENCE_BUILDER`）、`Parallel`（`parallel`）、`Each`（`each`，并发受 `min(self.concurrency, session.concurrency)` 约束）、`Route`（`route(branches, *, key=None, default=None)`，预计算 `_lookup` 隔离 `bool`/`int`）、`Loop`（`loop(..., on_exhausted="return"|"raise")` + `LoopExhaustedError` + `until` 挂载 `FlowContext`）；封闭联合 `AnyNode`、`NODE_TYPES`；
   - 无独立编译期模块：`NodeSpec.__post_init__` 一次性缓存轻量纯标量 `_CallArity` 与 `fallback_arity` 并统一拒绝 `functools.partial`；`Parallel._eval` 返回内部 `_ParallelOutput` 并在严格边界由 `unwrap_pipe` 解包；`Flow.__slots__ = ("_cached_hash",)` 按需槽缓存 `structure_hash(flow)`；
   - 节点级容错统一由 `NodeSpec.fallback` + `FallbackMiddleware`（位于 `before_retry` 外侧、`outer` 内侧）承担，`NodeContext` 暴露 `.name`/`.args`/`.kwargs`；
   - 跨步数据共享统一由 `ctx.state`（`RunState`，命名空间 `state:{run_id}`）承担；动态子流直接在 `async def` 节点内 `await subflow.arun(...)` 或 `await subflow.arun_with(args=(...), run_id=current_context().run_id)`。
5. **6 个 1 对 1 对称扩展包（全部单数 `protocol.py`）与纯依赖倒置（DIP）**：
   - `serializers/`（4 文件，5 导出）↔ `Serializer`：`CloudPickleSerializer`、`JsonSerializer(..., default=None)`、`dumps`、`loads`；
   - `storage/`（3 文件，2 导出，纯 stdlib）↔ `StateStore`：`MemoryStore`（统一支撑 `ctx.state`、`RunTracker`、`CheckpointMiddleware`，内置 `_NamespacePinnable` 纯 DIP 活跃 run 保护与不透明 UTF-8 键契约）；
   - `events/`（5 文件，11 导出）↔ `EventSink`：16 个正交 `EventKind`（含 `parallel.started`/`parallel.finished`/`each.finished`；`node.*` 附带 `tags`）、`FlowEvent`、`_safe_emit` 异常隔离、`MemoryEventBus`（有界 LRU + 慢消费者终态不挂死 + 同 `run_id` 重跑历史重置 + 实时/回放 `subscribe`）、`RunTracker`（按 `"$flow"`/`node_path`/`"$control:{path}"` 单 key 盲写 + `execution_id` epoch 幽灵节点清理投影 `RunSnapshot`/`NodeState`/`ControlState`）、`LoggingEventSink`；
   - `executors/`（3 文件，6 导出）↔ `NodeExecutor`：`LocalExecutor`（内部走零开销 `_run_local_node_call`）、`NodeCall`（含 `mark_cached`/`to_dict`/`from_dict`/`latest_attempt`，不可导入节点 `to_dict()` 抛 `FlowDefinitionError`）、`run_node_callable(..., validate=False, enforce_timeout=False)`（含 20ms AnyIO `cancel_event` 监听）、`run_node_callable_sync(..., validate=False, enforce_timeout=False)`、`resolve_node_ref`（支持 `"*"` 通配 tag 路由）；
   - `plugins/`（7 文件，15 导出，**0 依赖 `nodes/`、0 依赖 `_concurrency`**）↔ `Middleware`：5 个纯行为中间件（`FallbackMiddleware`、`RetryMiddleware`、`TimeoutMiddleware`、`PydanticValidationMiddleware`、`CheckpointMiddleware(version=, include_args=, validate_output=True)`）+ 上下文/信封导出；
   - `runners/`（3 文件，2 导出，纯 DIP）↔ `FlowRunner`（`arun(flow: Flow[Any], ...)`）：`LocalRunner`（零导入任何具体中间件、`MemoryStore`、`serializers/` 或具体 `events/` 实现，仅依赖 `NodeExecutor`/`Middleware`/`StateStore`/`_NamespacePinnable`/`EventSink` 协议；驱动共享 `run_id` 嵌套子流 `_ActiveRunFrame` 路径前缀 `sub{n}` 与 `detail={"nested": True}`）；
   - `runtime.py`（L8，3 导出：`Runtime`、`current_runtime`、`default_middlewares`，**0 依赖 `serializers/`**）是全库唯一 Composition Root（`@dataclass(frozen=True, slots=True, init=False)`、`Runtime.from_runner(runner)`、`override(validate=..., events=...)` 与 `store` 变更自动重绑 `RunTracker`/`CheckpointMiddleware`）。
6. **Newspaper Order（自上而下阅读顺序）与低复杂度**：每个模块顶部先放主公开入口（`__all__` 置底），底部沉淀私有辅助函数，全源码保持 `C901 <= 15`。

## 模块分层表（43 文件 + `py.typed`：5 顶层公开 + 8 文件 `nodes/` 包 + 6 扩展包 25 文件 + 5 私有积木）

| 模块 | 层级 / 可见性 | 职责 |
|---|---|---|
| `exceptions.py` | L0 公开 | 9 个框架异常（含 `LoopExhaustedError`、`RemoteNodeError`）+ `ErrorRecord`（含 `.to_exception()`、顶层 0 三方导入，惰性 Pydantic `TypeAdapter` + `@model_validator` 兼容 `Mapping` 与环检测），共 10 导出 |
| `_helpers.py` | L1a 私有 | 共享工具与 `NodePath` 路径段构造器（含 `subflow_segment`/`parse_node_path`/`PATH_PARALLEL_CONTROL`）：`EMPTY_MAPPING`、O(1) `FrozenMap` 短路 `freeze_mapping`（保留用户 `list`/`set` 原类型）、`qualified_name`、数值/字符串/标签/异常类型校验、签名检查、`validate_fallback_arity`（统一拒绝 `partial`）与 `attach_streamlet_note` |
| `spec.py` | L1b 公开 | 5 导出：`RetryPolicy(delay/max_delay/max_total)`（原生识别 `RemoteNodeError`）、`NodeSpec`（缓存 `_CallArity`/`fallback_arity`、统一拒绝 `partial`、只读 `.ref`、拒绝 `"*"` 通配 tag、`(module, qualname)` 引用序列化）、`resolve_node_ref`、`EMPTY_MAPPING`、`NodePath` |
| `_validation.py` | L2a 私有 | 统一 Pydantic v2 校验引擎（`_ValidationPlan`、有界弱缓存、单参数 `TYPE_CHECKING` 前向引用逐项降级并记 `DEBUG` 日志），供 `_context.py`、`plugins/validation.py` 与 `plugins/checkpoint.py` 共用 |
| `serializers/` | L2 公开序列化包 | 4 文件（L2a `protocol`/`cloudpickle`/`json`，L2b `__init__`，精确 5 导出）：`Serializer`、`CloudPickleSerializer`、`JsonSerializer(..., default=None)`、`dumps`/`loads` |
| `storage/` | L2 公开存储包 | 3 文件纯 stdlib（L2a `protocol`/`memory`，L2b `__init__`，精确 2 导出；`protocol.__all__` 锁定 1 项，含私有 `_NamespacePinnable`）：`StateStore`（不透明 UTF-8 键契约）、`MemoryStore`（引用计数活跃 pin 保护） |
| `events/` | L2 公开事件包 | 5 文件（L2a `protocol`，L2b `memory`/`tracker`/`logging`，L2c `__init__`，精确 11 导出）：`EventKind`（16 事件）、`FlowEvent`、`EventSink`、`MemoryEventBus`（有界 LRU + 慢消费者终态槽 + 重跑重置 + 实时/回放 `subscribe`）、`RunTracker`/`RunSnapshot`/`RunStatus`/`NodeState`/`NodeStatus`/`ControlState`（含 `execution_id` epoch 清理与活跃 pin）、`LoggingEventSink` |
| `_context.py` | L2b 私有 | `RunState`、`FlowContext`、`NodeContext`（含 `name`/`args`/`kwargs`）、`NodeCall`（含 per-leaf `_CallTracker`/`latest_attempt`/`mark_cached`/`to_dict`/`from_dict`）、`_ActiveRunFrame` 嵌套子流栈、`_safe_emit`/`_emit_event`、`_run_local_node_call`、`run_node_callable[_sync](..., validate=False, enforce_timeout=False)`、`_check_not_cancelled` |
| `_session.py` | L2c 私有 | `EvalContext`、`_ParallelOutput`、`unwrap_pipe`、`RunSession` 协议（含控制流上下文与事件发射）、`_RuntimeFacade`、`register_runtime_hook`/`get_runtime`、`extract_single_input` |
| `_concurrency.py` | L3 私有 | 极简 AnyIO 并发工具：`_run_parallel`（有界时直接委托 `_run_indexed_pool`）、`_run_indexed_pool`、`_unwrap_task_group_error` |
| `nodes/` | L4 公开节点包 | 8 文件纯净节点包（0 `Protocol`，精确 19 公开导出）：L4a `base.py`（合并 `Flow`/`Sequence`/`flatten_sequence`，0 `_SEQUENCE_BUILDER`）→ L4b 5 文件（`node`/`parallel`/`each`/`route`/`loop`，彼此 0 互引）→ L4c `tree.py` → L4d `__init__.py` |
| `flow.py` | L4e 公开 | 7 导出：`Flow`、`Node`、`parallel`、`each`、`route(branches, *, key=None, default=None)`、`loop(..., on_exhausted="return"|"raise")`、`@node` |
| `executors/` | L5 公开执行器包 | 3 文件（精确 6 导出）：`NodeExecutor`、`LocalExecutor`、`NodeCall`、`run_node_callable`、`run_node_callable_sync`、`resolve_node_ref` |
| `plugins/` | L6 公开插件包 | 7 文件纯行为插件包（**0 依赖 `nodes/`、0 依赖 `_concurrency`**，精确 15 导出）：`Middleware` + 5 个行为中间件（`FallbackMiddleware` 保留外层 `_deadline_mono` 并穿透远端 `FlowDefinitionError`、`RetryMiddleware` 联动 `max_total` 到 `_deadline_mono`、`PydanticValidationMiddleware` 薄封装、`TimeoutMiddleware`、`CheckpointMiddleware` 含 `version=`/`include_args=`/`validate_output=True`/`_bind_store`） |
| `runners/` | L7 公开运行器包 | 3 文件纯 DIP（精确 2 导出）：`FlowRunner`、`LocalRunner`（零导入具体中间件、`MemoryStore`、`serializers/` 或具体 `events/` 实现；仅依赖 `_NamespacePinnable` 保护活跃 `state:{run_id}`，发射 `flow.*`/`node.*` 含 `tags` 与控制流事件） |
| `runtime.py` | L8 公开总入口 | 3 导出（Composition Root，0 依赖 `serializers/`）：`Runtime`（`@dataclass(frozen=True, slots=True, init=False)`、`Runtime.from_runner(runner)`、`events=`、`override(validate=..., events=...)` 与自动重绑）、`current_runtime()`、`default_middlewares(before_retry=(), per_attempt=(), *, outer=(), after_validation=(), validate=True)` |
| `__init__.py` | L9 公开 | 纯重导出层，精确维护 17 个顶层公开符号 |

## 关键运行时不变式

- **显式单一有序中间件栈（纯 DIP 装配）**：`runtime.default_middlewares(before_retry=(), per_attempt=(), *, outer=(), after_validation=(), validate=True)` 顺序为 `(*outer, FallbackMiddleware(), *before_retry, RetryMiddleware(), TimeoutMiddleware(), *per_attempt, [PydanticValidationMiddleware()], *after_validation)`。`CheckpointMiddleware` 在 `before_retry` 中永不缓存 fallback 降级值，命中 JSON 缓存时自动按返回注解还原类型（`validate_output=True`）；`TimeoutMiddleware` 位于 `per_attempt` 外侧使限流/锁等待受 `@node(timeout=...)` 约束并拿到实时递减的 `call.remaining_timeout()`；`outer=[TimeoutMiddleware()]` 显式挂外层超时时，`FallbackMiddleware` 仅重置 `timeout=None` 并保留 `_deadline_mono`。
- **事件热路径零分配、异常隔离与屏蔽取消**：`Runtime()` 默认 `events=None`，未挂载 `events` 时零 `FlowEvent` 分配；所有框架派发的 `EventSink.emit()` 均通过 `_safe_emit` 捕获 `Exception` 记 warning（绝不吞 `BaseException`/取消），保障单 Sink 故障不中断业务或其他 Sink；`node.cancelled`/`flow.cancelled` 均在 `CancelScope(shield=True)` 内发射，不破坏取消传播。
- **活跃 run LRU 保护与嵌套子流隔离**：`MemoryStore` 实现私有 `_NamespacePinnable`（`storage.protocol.__all__` 仍精确 1 项），`LocalRunner.arun` 与 `RunTracker` 分别保护活跃 `state:{run_id}` 与 `trace:{run_id}` 不被并发短请求驱逐；同 `run_id` 嵌套子流自动分配 `sub{n}` 路径前缀与 `detail={"nested": True}`，零污染 SSE、快照与 Checkpoint。
- **per-leaf `_CallTracker` 物理隔离**：取消旧全局 `_CURRENT_ATTEMPT_BOX`，每次叶子调用创建独立 4 槽 `_CallTracker`，嵌套 `arun()` 零污染。
- **文档代码示例校验**：`tests/test_docs_examples.py` 自动执行 `README.md`、`docs/API参考.md`、`docs/插件开发指南.md` 与 `docs/核心架构设计文档.md` 中所有 ```` ```python ```` 代码块（纯签名展示块统一使用 ```` ```python compile-only ````）。修改文档后务必运行 `uv run --frozen pytest tests/test_docs_examples.py`。
