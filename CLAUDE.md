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
2. **4 个内置轻量核心依赖**：
   - `anyio>=4.4.0`（结构化并发 `create_task_group` / `CapacityLimiter`、统一超时 `CancelScope(deadline=...)`、同步线程桥 `to_thread.run_sync(..., abandon_on_cancel=True)` 与 `from_thread.run(...)`，兼容 `asyncio` / `trio`）；
   - `pydantic>=2.11.7,<3`（内置开箱输入/输出校验，支持 `OutputValidationError` 自愈重试，可替换或通过 `Runtime(validate=False)` / `metadata={"validate": False}` 关闭）；
   - `immutables>=0.21`（不可变 HAMT `Map`）；
   - `cloudpickle>=3.0.0`（跨进程序列化闭包、`lambda`、`__main__` 与 `@node`）。
   - 不引入 `tenacity`、`frozendict`、`attrs`、`structlog`、`opentelemetry-api`。
3. **严格无环 40 文件反转分层 DAG（5 顶层公开核心 + 9 文件纯净 `nodes/` 包 + 5 个 1 对 1 对称扩展包 22 文件 + 4 私有底层积木，含 `TYPE_CHECKING`、函数内局部导入与根 `__init__` 零回边）**：
   `L0: exceptions -> L1a: _helpers -> L1b: spec -> L2a: (serializers/{protocol, cloudpickle, json}, storage/{protocol, memory}) -> L2b: (_context, serializers/__init__, storage/__init__) -> L2c: _session -> L3: _concurrency -> L4: nodes/{base -> {node, sequence, parallel, each, route, loop} -> tree -> __init__} -> L4e: flow -> L5: executors/{protocol, local -> __init__} -> L6: plugins/{protocol, fallback, validation, timeout, retry, logging, tracker, checkpoint -> __init__} -> L7: runners/{protocol -> local -> __init__} -> L8: runtime -> L9: __init__`。
4. **6 个纯正交控制流节点 + 零编译期运行 + `Node(fallback=...)` + `ctx.state`**：
   - 全库只保留 6 个不可再简的纯控制流节点：`Node`（支持 `.with_name(...)`、`.with_fallback(...)`，暴露 `.fn`/`.name`/`.tags`/`.retry`/`.timeout`/`.metadata`/`.fallback` 属性面，自动只读函数定位 `spec.ref`）、`Sequence`（唯一运算符 `>>`）、`Parallel`（`parallel`）、`Each`（`each`）、`Route`（`route`、`RouteKey = str | int | bool | Enum`）、`Loop`（`loop`）；封闭联合 `AnyNode`、`NODE_TYPES`；
   - 无独立编译期模块：`NodeSpec.__post_init__` 一次性缓存轻量纯标量 `_CallArity` 与 `fallback_arity`；`Parallel._eval` 返回内部 `_ParallelOutput` 并在 5 处严格边界由 `unwrap_pipe` 解包；`Flow.__slots__ = ("_cached_hash",)` 按需槽缓存 `structure_hash(flow)`；
   - 节点级容错统一由 `NodeSpec.fallback` + `FallbackMiddleware`（最外层）承担；
   - 跨步数据共享统一由 `ctx.state`（`RunState`，底层统一 `StateStore`，命名空间 `state:{run_id}`）承担；动态子流直接在 `async def` 节点内 `await subflow.arun(...)` 或 `await subflow.arun_with(args=(...), run_id=current_context().run_id)`。
5. **5 个 1 对 1 对称扩展包（全部单数 `protocol.py`）与纯依赖倒置（DIP）**：
   - `serializers/`（4 文件，5 导出）↔ `Serializer`：`CloudPickleSerializer`、`JsonSerializer`、`dumps`、`loads`；
   - `storage/`（3 文件，2 导出，纯 stdlib）↔ `StateStore`：`MemoryStore`（统一支撑 `ctx.state`、`RunTrackerMiddleware`、`CheckpointMiddleware`）；
   - `executors/`（3 文件，6 导出）↔ `NodeExecutor`：`LocalExecutor`、`NodeCall`、`run_node_callable`、`run_node_callable_sync`、`resolve_node_ref`（支持 `"*"` 通配 tag 路由）；
   - `plugins/`（9 文件，19 导出，**0 依赖 `nodes/`、0 依赖 `_concurrency`**）↔ `Middleware`（`plugins/protocol.py` 仅定义 `Middleware`）：上下文/`RunState`/信封与调用原语、5 个核心内置中间件（`FallbackMiddleware`、`RetryMiddleware`、`PydanticValidationMiddleware`、`TimeoutMiddleware`、`LoggingMiddleware`），以及 2 个严格默认不加载且默认共享 `Runtime.store` 的按需有状态插件（`RunTrackerMiddleware`/`NodeState`/`NodeStatus`（4 态）与 `CheckpointMiddleware`）；
   - `runners/`（3 文件，2 导出，纯 DIP）↔ `FlowRunner`（`arun(flow: Flow[Any], ...)`）：`LocalRunner`（零导入任何具体中间件类、`MemoryStore` 或 `serializers/`，仅依赖 `NodeExecutor`/`Middleware`/`StateStore` 协议）；
   - `runtime.py`（L8，3 导出：`Runtime`、`current_runtime`、`default_middlewares`，**0 依赖 `serializers/`**）是全库唯一装配默认实现（`LocalRunner`、`LocalExecutor`、`MemoryStore`、核心中间件栈）的 Composition Root。
6. **Newspaper Order（自上而下阅读顺序）与低复杂度**：每个模块顶部先放主公开入口（`__all__` 置底），底部沉淀私有辅助函数，全源码保持 `C901 <= 15`。

## 模块分层表（40 文件 + `py.typed`：5 顶层公开 + 9 文件 `nodes/` 包 + 5 扩展包 22 文件 + 4 私有积木）

| 模块 | 层级 / 可见性 | 职责 |
|---|---|---|
| `exceptions.py` | L0 公开 | 7 个框架异常（`NodeTimeoutError.timeout` 统一命名）+ `ErrorRecord`（含 `to_dict`/`from_dict` 环检测 JSON 编解码、`attempts`、`exception` 与序列化剥离 `__reduce__`），共 8 导出，全员 pickle/cloudpickle 安全 |
| `_helpers.py` | L1a 私有 | 全仓共享基础工具 + 合并后的 `NodePath` 格式化与路径段构造器：`EMPTY_MAPPING`、冻结映射、`qualified_name`、数值/标签/异常类型校验、签名检查、`validate_fallback_arity` 与 `attach_streamlet_note` |
| `spec.py` | L1b 公开 | 5 项公开导出：`RetryPolicy`（含 `_is_exception_retryable`）、`NodeSpec`（含缓存 `_CallArity`/`fallback_arity`/只读 `.ref`/拒绝 `"*"` 通配 tag/`(module, qualname)` 引用序列化 `__reduce__`）、`resolve_node_ref`、`EMPTY_MAPPING`、`NodePath` |
| `serializers/` | L2 公开序列化包 | 4 文件序列化包（L2a `protocol.py`/`cloudpickle.py`/`json.py` 彼此 0 互引，L2b `__init__.py` 精确 5 导出）：`Serializer`、`CloudPickleSerializer`、`JsonSerializer` 与默认 `dumps`/`loads` |
| `storage/` | L2 公开存储包 | 3 文件纯 stdlib 存储包（L2a `protocol.py`/`memory.py` 彼此 0 互引，L2b `__init__.py` 精确 2 导出）：`StateStore`（5 方法异步协议）与 `MemoryStore`（线程安全有界 LRU 默认实现） |
| `_context.py` | L2b 私有 | `RunState`（`state:{run_id}` 命名空间）、`FlowContext`（暴露 `.state`）、`NodeContext`、`NodeCall`、`NextCall`、类式 `use_flow_context`、`current_context()`、`run_node_callable`（原生 `threading.Event` + `finished` 守卫）/`run_node_callable_sync`、`_check_not_cancelled` 与类式 `_AttemptTrackerScope` |
| `_session.py` | L2c 私有 | 轻量 AST 求值会话层：`EvalContext`、`_ParallelOutput`、`unwrap_pipe`、极简 `RunSession` 协议（1 方法 `run_leaf` + 1 属性 `concurrency`）、`_RuntimeFacade`、`register_runtime_hook`/`get_runtime` 与 `extract_single_input` |
| `_concurrency.py` | L3 私有 | 极简 AnyIO 并发工具：`_run_parallel`、`_run_indexed_pool`、`_unwrap_task_group_error`（零自研轮询取消事件、零重入守卫） |
| `nodes/` | L4 公开节点包 | 9 文件纯净节点树包（0 `Protocol`，精确 19 公开导出）：L4a `base.py`（`Flow[OutT_co]` 含 `_cached_hash` 槽、唯一 `>>` 运算符与 1 个 `_SEQUENCE_BUILDER` 回调）→ L4b 一类一文件 6 节点（`node`/`sequence`/`parallel`/`each`/`route`/`loop`，彼此 0 互引）→ L4c `tree.py`（`AnyNode`/`NODE_TYPES`/`walk_nodes`/`iter_children_with_segments`/槽缓存 `structure_hash`/`default_flow_name`）→ L4d `__init__.py` |
| `flow.py` | L4e 公开 | 7 项公开导出：重导出 `Flow`/`Node`，提供 4 个显式组合构建器（`parallel`/`each`/`route`/`loop`）与支持 `fallback` 的精简 `@node` 重载 |
| `executors/` | L5 公开执行器包 | 3 文件执行器包（精确 6 导出）：`NodeExecutor`、`LocalExecutor`、`NodeCall`、`run_node_callable`、`run_node_callable_sync`、`resolve_node_ref` |
| `plugins/` | L6 公开插件包 | 9 文件无环插件包（**0 依赖 `nodes/`、0 依赖 `_concurrency`**，8 个 L6a 子模块彼此 0 互引，`protocol.py` 仅定义 `Middleware`，L6b `__init__.py` 精确 19 导出）：5 个核心内置中间件（`FallbackMiddleware` 直读 `spec.fallback_arity`、`RetryMiddleware` 原生 `threading.Event`、`PydanticValidationMiddleware` 极简 `get_type_hints` + PEP 695/cloudpickle 补丁 + 有界弱缓存 + 2 行 `metadata["validate"] is False`、`TimeoutMiddleware` 原生 `threading.Event`、`LoggingMiddleware`）与 2 个按需有状态中间件（`RunTrackerMiddleware` 4 态 `NodeStatus`、`CheckpointMiddleware`，均保留 3 行 `_bound_store`） |
| `runners/` | L7 公开运行器包 | 3 文件纯 DIP 运行器包（精确 2 导出）：`FlowRunner`（直收 `Flow[Any]`）、`LocalRunner`（零导入具体中间件、`MemoryStore` 或 `serializers/`；30 行 `_build_call_args` 运行时分发；支持 `"*"` 通配 tag 路由）与实现 1+1 `RunSession` 的 `_LocalRunSession` |
| `runtime.py` | L8 公开总入口 | 3 项公开导出（Composition Root，0 依赖 `serializers/`、零全局编译缓存）：`Runtime`（只留 `.runner`/`.store` 属性与轻量 `override()`）、`current_runtime()`、`default_middlewares()` |
| `__init__.py` | L9 公开 | 纯重导出层，精确维护 17 个顶层公开符号 |

## 测试文件清单

- `tests/conftest.py`：共享测试夹具与缓存清理
- `tests/_worker_fixtures.py`：跨进程序列化、带 `fallback`/`with_name`/`ctx.state` 的子进程 Worker 夹具
- `tests/test_usecase_composition.py`：6 节点显式编排、`.with_name()`、零 `compiler.py` 全部 26 项管道/拆包/`Loop`/`NO_PIPE` 边界与 `flow.run_with/arun_with`
- `tests/test_usecase_concurrency.py`：并发限流、结构化取消、`parallel` 部分失败、`Runtime(concurrency=N)` 并发重入零死锁、`Runtime.override()` 与 `Runtime(store=...)`
- `tests/test_usecase_resilience.py`：`@node(fallback=...)`/`.with_fallback(...)`、`FallbackMiddleware`、`RetryPolicy`、原生 `threading.Event` 5 大取消不变量、单步超时、外部取消传播、0 GC 泄漏
- `tests/test_usecase_validation.py`：精简版 `PydanticValidationMiddleware`（PEP 563、PEP 695、cloudpickle 闭包、局部类降级、`metadata["validate"]=False`、`InputValidationError` vs `OutputValidationError` 自愈重试、有界弱引用缓存）
- `tests/test_usecase_plugins_spi.py`：中间件栈、`default_middlewares(before_retry=..., per_attempt=...)`、`tags` 通配路由、`FlowRunner` 包装与 `MockExecutor` 测试配方
- `tests/test_usecase_storage_plugins.py`：`RunState`（`ctx.state` async/sync、并发共享、嵌套 `arun`/`arun_with` 隔离、主线程误调保护、5,000 次 LRU 有界驱逐）、`Serializer`、`StateStore`/`MemoryStore`、4 态 `RunTrackerMiddleware`、`CheckpointMiddleware`
- `tests/test_usecase_ir_and_contracts.py`：6 核心节点不可变性、`NodePath` 格式化、`RouteKey` 标量校验、`Flow._cached_hash` 冷热态序列化/`replace`/`==`/`hash()`、`nodes/` 9 文件零 `Protocol` 守卫、40 文件无环 DAG、`plugins/` 零依赖 `nodes/` & `_concurrency`、纯 DIP 守卫、40/40 冷导入与纯度守卫
- `tests/test_usecase_distributed_and_serialization.py`：跨进程序列化、`cloudpickle`、`Flow._cached_hash` 冷热态跨 `spawn` 进程往返、4 组 `PYTHONHASHSEED` 哈希一致性
- `tests/test_docs_examples.py`：自动提取并执行 4 份 Markdown 文档中的全部 `python` 代码块（`-W error`）
- `tests/typecheck/public_api.py`：17 个顶层导出、`Node.with_name`/`with_fallback`/`@node(fallback=...)`、`RunState`、5 大扩展包协议与 6 节点 `AnyNode` 穷尽检查的 `mypy --strict` 回归用例

## 关键运行时不变式

- **显式单一有序中间件栈（纯 DIP 装配）**：`runtime.default_middlewares(before_retry=(), per_attempt=(), *, validate=True)` 顺序为 `(*before_retry, FallbackMiddleware(), RetryMiddleware(), *per_attempt, [PydanticValidationMiddleware()], TimeoutMiddleware())`。`runners/local.py` 零导入具体中间件、`MemoryStore` 或 `serializers/`，由 `Runtime` 唯一装配注入。
- **零 `_ParallelOutput` 泄漏**：`Parallel._eval` 汇总分支前先 `unwrap_pipe` 再封装 `_ParallelOutput`，`eval_root`、`Each._eval`（输入与输出）、`Route._eval`、`Loop._eval`（`until` 回调）与 `_build_call_args` 单参分发均严格解包为原生 `tuple`；普通节点返回原生 `tuple` 绝不误拆包。
- **原生 `threading.Event` 取消与兜底边界**：每次 `RetryMiddleware` / `TimeoutMiddleware` / `run_leaf` 尝试创建全新 `threading.Event()`；异步节点自身 `finally:` 块内通过 `not finished and same_thread and _is_current_task_cancelled()` 立即可见 `True` 并锁定事件；正常完成或业务异常后 `finished = True` 永久冻结为 `False`；`FallbackMiddleware` 仅捕获 `Exception`（且透传 `FlowDefinitionError`），绝不吞 `BaseException` / AnyIO 取消；`CancelScope(shield=True)` 清理子流拿到全新 `False` 事件。
- **`ctx.state` 命名空间隔离与同步桥**：`RunState` 使用独立命名空间 `state:{run_id}`（与 `trace:{run_id}` / `checkpoint:{run_id}` 零冲突）；节点内调用 `await subflow.arun(...)` 开启独立 `run_id`，调用 `await subflow.arun_with(args=(...), run_id=current_context().run_id)` 共享父 `ctx.state`；在 `Runtime(concurrency=N)` 下可安全并发重入、零死锁。
- **文档代码示例校验**：`tests/test_docs_examples.py` 自动执行 `README.md`、`docs/API参考.md`、`docs/插件开发指南.md` 与 `docs/核心架构设计文档.md` 中所有 ```` ```python ```` 代码块（纯签名展示块统一使用 ```` ```python compile-only ````）。修改文档后务必运行 `uv run --frozen pytest tests/test_docs_examples.py`。
