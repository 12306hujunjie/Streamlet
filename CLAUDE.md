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
uv run --frozen --no-dev --isolated python -W error -c "import streamlet; assert len(streamlet.__all__) == 20; print(streamlet.__version__)"
uv build                                          # 验证打包（提交前清理 dist/）
```

- 覆盖率门禁以 `pyproject.toml` 为唯一配置源（`[tool.coverage.run] branch = true`、`[tool.coverage.report] fail_under = 95`、`precision = 2`）。
- `mypy` 为 `strict = true`、`warn_unreachable = true`；`ruff` 采用 Google docstring 规范（行宽 88、双引号、mccabe `max-complexity = 15`，0 `# noqa`），`tests/` 下豁免 `D`/`F403`/`F405`/`B011`/`C901`。
- `bandit -r src/ -q` 须保持 0 告警、0 `# nosec`；`src/` 下零直接 `asyncio`、`pydantic_core`、`typing_extensions`、`<locals>`、`__tracebackhide__`、`# type: ignore`、`print(` 引用（全部并发/取消通过 `anyio`）。
- `.pre-commit-config.yaml` 中所有质量门禁均经由 `repo: local` + `uv run --frozen ...` 执行；CI 工作流 `.github/workflows/test.yml` 覆盖 Python `3.10`–`3.14`。

## 核心架构红线

1. **顶层导出精确 20 个**：`streamlet.__all__` 锁定为：
   - 核心编排与运行（7）：`node`、`Node`、`Flow`、`Runtime`、`RetryPolicy`、`Result`、`ErrorRecord`
   - 流程组合与占位（7）：`parallel`、`each`、`route`、`loop`、`safe`、`alias`、`CAUGHT_ERROR`
   - 运行期上下文（1）：`current_context`
   - 核心异常（5）：`StreamletError`、`FlowDefinitionError`、`InputValidationError`、`OutputValidationError`、`RoutingError`
2. **4 个内置轻量核心依赖**：
   - `anyio>=4.4.0`（结构化并发 `create_task_group` / `CapacityLimiter`、统一超时 `CancelScope(deadline=...)`、同步线程桥 `to_thread.run_sync(..., abandon_on_cancel=True)`，兼容 `asyncio` / `trio`）；
   - `pydantic>=2.11.7,<3`（内置开箱输入/输出校验，支持 `OutputValidationError` 自愈重试，可替换或通过 `Runtime(validate=False)` 关闭）；
   - `immutables>=0.21`（不可变 HAMT `Map`）；
   - `cloudpickle>=3.0.0`（跨进程序列化闭包、`lambda`、`__main__` 与 `@node`）。
   - 不引入 `tenacity`、`frozendict`、`attrs`、`structlog`、`opentelemetry-api`。
3. **严格无环 46 文件反转分层 DAG（6 顶层公开核心 + 13 文件纯净 `nodes/` 包 + 5 个 1 对 1 对称扩展包 21 文件 + 6 私有底层积木，含 `TYPE_CHECKING`、函数内局部导入与根 `__init__` 零回边）**：
   `L0: exceptions -> L1a: _helpers -> L1b: _node_path -> L1c: spec -> L2: (_results/_context/_session, serializers/{protocol, cloudpickle, json -> __init__}) -> L3: _concurrency -> L4: nodes/{base -> {node, bound, alias, sequence, parallel, each, route, loop, safe, catch} -> tree -> __init__} -> L4e: flow -> L5: (compiler, executors/{protocol, local -> __init__}, storage/{protocol, memory -> __init__}) -> L6: plugins/{protocols, validation, timeout, retry, logging, tracker, checkpoint -> __init__} -> L7: runners/{protocol -> local -> __init__} -> L8: runtime -> L9: __init__`。
4. **统一 `Flow + Node` 组合节点树**：全库只保留 `Flow` 和 `Node` 两个核心概念（10 种不可再简核心节点类，封闭联合 `AnyNode`、`NODE_TYPES`、7 对大小写对称构建器、`RouteKey = str | int | bool | Enum`、`Flow.compile() -> CompiledFlow`、`node_path`/`NodePath`、`Each` 路径段 `e{i}`/`e*`），彻底消除双树与冗余分发表。
5. **5 个 1 对 1 对称扩展包与纯依赖倒置（DIP）**：
   - `serializers/`（4 文件，5 导出）↔ `Serializer`：`CloudPickleSerializer`、`JsonSerializer`、`dumps`、`loads`；
   - `storage/`（3 文件，2 导出，纯 stdlib）↔ `StateStore`：`MemoryStore`；
   - `executors/`（3 文件，2 导出）↔ `NodeExecutor`：`LocalExecutor`；
   - `plugins/`（8 文件，24 导出）↔ `Middleware`：上下文/信封/结果/序列化便捷函数、4 个核心内置中间件，以及 2 个严格默认不加载的按需有状态插件（`RunTrackerMiddleware`/`NodeState`/`NodeStatus` 与 `CheckpointMiddleware`）；
   - `runners/`（3 文件，2 导出，纯 DIP）↔ `FlowRunner`：`LocalRunner`（零导入任何具体中间件类）；
   - `runtime.py`（L8，3 导出：`Runtime`、`current_runtime`、`default_middlewares`）是全库唯一装配默认实现的总入口（Composition Root）。
6. **Newspaper Order（自上而下阅读顺序）与低复杂度**：每个模块顶部先放主公开入口（`__all__` 置底，前 10–80 行内可见），底部沉淀私有辅助函数，全源码保持 `C901 <= 15`。

## 模块分层表（46 文件 + `py.typed`：6 顶层公开 + 13 文件 `nodes/` 包 + 5 扩展包 21 文件 + 6 私有积木）

| 模块 | 层级 / 可见性 | 职责 |
|---|---|---|
| `exceptions.py` | L0 公开 | 8 个框架异常（`StreamletError` 体系，统一 `node_path` 与 `RetryExhaustedError.attempt_errors` 纯字符串摘要）+ 1 个非故障控制流信号（`FlowControlSignal`），共 9 导出，全员 pickle/cloudpickle 安全 |
| `_helpers.py` | L1a 私有 | 全仓共享基础工具：`EMPTY_MAPPING`、冻结映射、`qualified_name`、数值/标签校验、签名检查与绑定、异常组展平、统一 `is_exception_retryable`、`attach_streamlet_note` |
| `_node_path.py` | L1b 私有 | 节点路径编解码与静态化（`NodePath`/`format_node_path`/`parse_node_path`/`to_static_path`，`Each` 对齐为 `e{i}`/`e*`）、规范路径段构造器、节点字段深冻结与异常类型校验 |
| `spec.py` | L1c 公开 | 6 项公开导出：`RetryPolicy`（含 `max_total_seconds` 与 `retry_if`）、`NodeSpec`（`(module, qualname)` 引用序列化 `__reduce__`）、`ErrorSentinel`、`CAUGHT_ERROR`、`EMPTY_MAPPING`、`NodePath` |
| `_results.py` | L2a 私有 | `ErrorRecord`（含 `node_path`）、`Result`（含 `unwrap_or`/`unwrap_error`）与 `_error_record_from_exception`（由 `plugins/` 和 `__init__.py` 统一对外重导出） |
| `serializers/` | L2 公开序列化包 | 4 文件序列化包（L2a `protocol.py`/`cloudpickle.py`/`json.py` 彼此 0 互引，L2b `__init__.py` 精确 5 导出）：`Serializer`、`CloudPickleSerializer`、`JsonSerializer` 与默认 `dumps`/`loads` |
| `_context.py` | L2b 私有 | `FlowContext`、`NodeContext`（含 `path`/`attempt`/`last_error` 与 `__reduce__`）、`NodeCall`（含 `node_path`）、`NO_PIPE`、`NextCall`、类式 `use_flow_context`、`current_context()`、`run_node_callable[_sync]`（零依赖 `nodes/`） |
| `_session.py` | L2c 私有 | 内部求值会话协议与钩子层：`EvalContext`、`SavedOutputs`、瘦 `RunSession` 协议（5 方法 + 1 属性）、`_RuntimeFacade` 协议、`register_hooks`/`get_runtime`/`get_compile_hook` 及求值辅助函数（零依赖 `nodes/` 与 `runtime.py`） |
| `_concurrency.py` | L3 私有 | AnyIO 并发与取消基础设施：`_run_parallel`、`_run_indexed_pool`（`each()` 有界固定 Worker Pool）、`_ScopedCancelEvent`、类式零突变 `ContextVar` 守卫与有界并发重入守卫 |
| `nodes/` | L4 公开节点包 | 13 文件纯净节点树包（0 `Protocol`，精确 31 公开导出）：L4a `base.py`（`Flow[OutT_co]`/`OutputRef`/`PipeMode`/`ResolvedRef`/`CompiledFlow`/运算符钩子注册）→ L4b 一类一文件 10 节点（`node`/`bound`/`alias`/`sequence`/`parallel`/`each`/`route`/`loop`/`safe`/`catch`，彼此 0 互引）→ L4c `tree.py`（`AnyNode`/`NODE_TYPES`/`walk_nodes`/`iter_children_with_segments`/`structure_hash`/`default_flow_name`）→ L4d `__init__.py`（注册运算符构造器并统一对外重导出） |
| `flow.py` | L4e 公开 | 9 项公开导出：重导出 `Flow`/`Node`，提供 7 对对称 DSL 构建器（`parallel`/`each`/`route`/`loop`/`safe`/`alias`）与完整 `@node` 重载 |
| `compiler.py` | L5 公开 | 5 项公开导出：重导出 `CompiledFlow`/`PipeMode`/`ResolvedRef`/`to_static_path`，提供 `compile_flow()` 与纯值 `_CachedPlan`（不持有 `root` 或 `NodeSpec`/`fn`，`materialize(root)` 现收 `node_specs`）；两处 `match node:` 均带 Python 3.10 兼容 `NoReturn` 穷尽检查 |
| `executors/` | L5 公开执行器包 | 3 文件执行器包（L5a `protocol.py`/`local.py` 彼此 0 互引，L5b `__init__.py` 精确 2 导出）：`NodeExecutor`（零继承异步协议，亦由 `plugins/` 重导出）与 `LocalExecutor`（默认进程内执行器） |
| `storage/` | L5 公开存储包 | 3 文件纯 stdlib 存储包（L5a `protocol.py`/`memory.py` 彼此 0 互引，L5b `__init__.py` 精确 2 导出）：`StateStore`（5 方法异步协议）与 `MemoryStore`（线程安全有界 LRU 默认实现） |
| `plugins/` | L6 公开插件包 | 8 文件无环插件包（L6a `protocols.py`/`validation.py`/`timeout.py`/`retry.py`/`logging.py`/`tracker.py`/`checkpoint.py` 彼此 0 互引，L6b `__init__.py` 精确 24 导出）：`Middleware` 协议、`NodeExecutor` 重导出、`dumps`/`loads`、统一重导出 `_results`/`_context` 符号、4 个核心内置中间件，以及 2 个默认不加载的按需有状态中间件（`RunTrackerMiddleware`/`NodeState`/`NodeStatus`、`CheckpointMiddleware`） |
| `runners/` | L7 公开运行器包 | 3 文件纯 DIP 运行器包（L7a `protocol.py` → L7b `local.py` → L7c `__init__.py`，精确 2 导出）：`FlowRunner`、`LocalRunner`（零导入任何具体中间件）与实现 5+1 `RunSession` 协议的 `_LocalRunSession` |
| `runtime.py` | L8 公开总入口 | 3 项公开导出（Composition Root）：`Runtime` 门面、`current_runtime()`、`default_middlewares()`，负责装配默认实现与有界身份弱引用缓存 `_WeakFlowCache(maxsize=4096)`，模块加载时调用 `_session.register_hooks(...)` |
| `__init__.py` | L9 公开 | 纯重导出层，精确维护 20 个顶层公开符号 |

## 测试文件清单

- `tests/conftest.py`：共享测试夹具与缓存清理
- `tests/_worker_fixtures.py`：跨进程序列化与子进程 Worker 测试辅助函数
- `tests/test_usecase_composition.py`：串联、预填参数、并行拆参、`each()`、`route()`、`loop()`、`alias()` + `.output`、动态子流
- `tests/test_usecase_concurrency.py`：并发限流、结构化取消、有界并发重入守卫、`anyio` 同步/异步桥接
- `tests/test_usecase_resilience.py`：`RetryPolicy`、单步超时、外部取消传播、异常兜底 `|`、`safe()` / `Result` / `ErrorRecord`、`FlowControlSignal`
- `tests/test_usecase_validation.py`：Pydantic v2 入出参校验、输出自愈重试、`clear_validation_cache`、局部类型注解降级、递归懒迭代器包装
- `tests/test_usecase_plugins_spi.py`：中间件栈、`default_middlewares(before_retry=..., per_attempt=...)`、`tags` 路由、`FlowRunner` 包装与 `MockExecutor` 测试配方
- `tests/test_usecase_storage_plugins.py`：`Serializer` / `CloudPickleSerializer` / `JsonSerializer`、`StateStore` / `MemoryStore`、`RunTrackerMiddleware`、`CheckpointMiddleware` 与默认 `Runtime()` 零隐式加载验证
- `tests/test_usecase_ir_and_contracts.py`：10 种核心节点不可变性、`NodePath` 可逆编解码、`RouteKey` 标量校验、`structure_hash`、`_WeakFlowCache` 零 GC 泄漏与有界 LRU 淘汰、`nodes/` 13 文件零 `Protocol` 守卫、46 文件无环 DAG、纯 DIP 守卫、46/46 冷导入与纯度守卫
- `tests/test_usecase_distributed_and_serialization.py`：跨进程序列化、`cloudpickle`、`NodeCall` 本地资源剥离、多进程 Worker 闭环
- `tests/test_docs_examples.py`：自动提取并执行 4 份 Markdown 文档中的全部 `python` 代码块（`-W error`）
- `tests/typecheck/public_api.py`：公开 API、5 大扩展包协议、`Flow.compile() -> CompiledFlow` 与 10 节点 `AnyNode` 封闭联合体 `assert_never` 穷尽检查的 `mypy --strict` 回归用例

## 关键运行时不变式

- **显式单一有序中间件栈（纯 DIP 装配）**：`runtime.default_middlewares(before_retry=(), per_attempt=(), *, validate=True)` 顺序为 `(*before_retry, RetryMiddleware(), *per_attempt, [PydanticValidationMiddleware()], TimeoutMiddleware())`（严格只含核心中间件，绝不默认加载 `RunTrackerMiddleware` 或 `CheckpointMiddleware`）。`runners/local.py` 零导入具体中间件，由 `Runtime` 唯一装配注入。
- **单步超时与外部取消边界**：`TimeoutMiddleware` 独占单次尝试的 `anyio.CancelScope(deadline=...)` 并抛出 `NodeTimeoutError`，通过 `scope.cancelled_caught` 区分框架超时与业务 `TimeoutError`；整条异步流总超时交由外层标准 `anyio.fail_after(...)` / `asyncio.wait_for(...)` 处理。
- **故障与控制流边界**：`FlowDefinitionError` 与 `FlowControlSignal(BaseException)` 永远穿透 `|` 与 `safe()`；4 类绝对不会重试的异常（`FlowDefinitionError`/`InputValidationError`/`RetryExhaustedError`/`UnexpectedAwaitableError`）即使写入 `retry_on` 或 `retry_if` 返回 `True` 也不生效；`_LocalRunSession.error_origins` 与类式 `ContextVar` 守卫保证异常归因零对象突变（兼容 `@dataclass(frozen=True)` 自定义异常）。
- **有界零泄漏身份弱缓存**：`runtime._WeakFlowCache(maxsize=4096)` 按 `id(root)` + `weakref.ref` 校验身份并缓存纯值 `_CachedPlan`（不持有 `root` 或 `NodeSpec`/`fn`），彻底消除自捕获闭包/循环引用泄漏、同值 `Bound` 缓存碰撞与无界增长。
- **纯公开稳定 API 与校验边界**：`src/streamlet/` 严格只调用 Python 标准库与 4 个核心依赖的公开稳定 API（零私有类名/模块名嗅探、零 `<locals>` 拆分与 typing-AST 重写）；运行时校验完全遵循 Pydantic v2 公开 `TypeAdapter` 契约，超出原生 `TypeAdapter` 支持范围的注解（如 `typing.Self`、含任意自定义对象字段的裸 `dataclass`/`TypedDict` 或无法解析的局部前向引用）会安全跳过校验而不中断执行，需严格校验自定义对象容器时请使用 `BaseModel` 或为 `dataclass`/`TypedDict` 声明 `__pydantic_config__`。
- **文档代码示例校验**：`tests/test_docs_examples.py` 自动执行 `README.md`、`docs/API参考.md`、`docs/插件开发指南.md` 与 `docs/核心架构设计文档.md` 中所有 ```` ```python ```` 代码块（纯签名展示块统一使用 ```` ```python compile-only ````）。修改文档后务必运行 `uv run --frozen pytest tests/test_docs_examples.py`。
