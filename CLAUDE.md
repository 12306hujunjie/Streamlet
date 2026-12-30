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
- `bandit -r src -q` 须保持 0 告警、0 `#nosec`；`src/` 下零直接 `asyncio` 引用（全部并发/取消通过 `anyio`）。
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
3. **严格无环 21 文件 DAG（13 单文件 + 2 四文件子包，对外 9 公开 + 6 私有模块/包，连 `TYPE_CHECKING` 也零回边）**：
   `L0: (exceptions, _route_key) -> L1: _helpers -> L2a: _step_ops -> L2b: steps -> L3: compiler -> L4: plugins/{outcomes -> context -> protocols -> __init__} -> L5: (validation, _concurrency) -> L6: _middlewares/{timeout, retry, logging -> __init__} -> L7a: _evaluator -> L7b: runner -> L8: runtime -> L9: flow -> L10: __init__`。
4. **4 个正交插件协议**（位于 `streamlet.plugins`）：`FlowRunner`、`NodeExecutor`、`Middleware`、`ExtensionHandler`（配套 `ChildEvaluator`）。
5. **Newspaper Order（自上而下阅读顺序）与低复杂度**：每个模块顶部先放主公开入口（`__all__` 置底，前 10–75 行内可见），底部沉淀私有辅助函数，全源码保持 `C901 <= 15`。

## 模块分层表（21 文件：9 公开模块/包 + 6 私有模块/包）

| 模块 | 层级 / 可见性 | 职责 |
|---|---|---|
| `exceptions.py` | L0 公开 | 9 个框架异常（`StreamletError` 体系，含 `step_path` 与 `RetryExhaustedError.attempt_errors` 零回边纯字符串摘要）+ 1 个非故障控制流信号（`FlowControlSignal`），全员 pickle/cloudpickle 安全 |
| `_route_key.py` | L0 私有 | 零内部依赖的路由键引擎：`contains_nan`、`route_key_equals`、`normalize_route_key`、`format_route_key` |
| `_helpers.py` | L1 私有 | 全仓共享基础工具：`EMPTY_MAPPING`、冻结映射、数值/标签校验、签名检查与绑定、异常组展平、统一 `is_exception_retryable`、`assert_all_step_types_covered` |
| `_step_ops.py` | L2a 私有 | 步骤路径编解码（`StepPath`/`format_step_path`/`parse_step_path`）、20 个规范路径段常量与构造器、步骤字段冻结与异常类型校验 |
| `steps.py` | L2b 公开 | 27 个公开导出：`EMPTY_MAPPING`、`STEP_TYPES`、11 种冻结步骤类、`NodeSpec`、`RetryPolicy`、`OutputRef`、`CAUGHT_ERROR`、`StepPath` 编解码重导出、`structure_hash`、`walk_steps`、`iter_children_with_segments` |
| `compiler.py` | L3 公开 | `CompiledFlow`（`immutables.Map` 按 `StepPath` 索引、`tags` `@property`）、`PipeMode`（含 `UNPACK_PARALLEL`）、`ResolvedRef`（含 `relative_path`）、`compile_flow()`、`to_static_path()`、单函数 `match step:` 循环复检 |
| `plugins/` | L4 公开子包 | 4 文件无环子包（`outcomes.py` L4a / `context.py` L4b / `protocols.py` L4c / `__init__.py` L4d），精确 20 个公开导出：4 个零继承核心协议（`FlowRunner`/`NodeExecutor`/`Middleware`/`ExtensionHandler`）+ `ChildEvaluator`、`FlowContext`/`NodeContext`/`current_context()`、`NodeCall`/`ExtensionContext`、`Result`、`ErrorRecord`、`NO_PIPE`、`EMPTY_MAPPING`、`dumps`/`loads`、`run_node_callable[_sync]`、`use_flow_context` |
| `validation.py` | L5 公开 | 内置 Pydantic v2 中间件：`PydanticValidationMiddleware`（预绑定 `_ValidationPlan`、位置参数身份零拷贝快路径与弱引用零泄漏反射缓存）、`validate_value`、`get_type_adapter`、`clear_validation_cache` |
| `_concurrency.py` | L5 私有 | AnyIO 并发与取消基础设施：`_run_parallel`、`_run_indexed_pool`（`each()` 有界固定 Worker Pool）、`_ScopedCancelEvent`、类式零突变 `ContextVar` 守卫、有界并发重入守卫、统一 `cap_timeout_to_flow_deadline`、`_FlowTimeoutTracker` |
| `_middlewares/` | L6 私有子包 | 4 文件无环子包（L6a `timeout.py`/`retry.py`/`logging.py` 彼此 0 互引，L6b `__init__.py` 无 `__all__`）：3 个内置中间件、`default_middlewares()` 与 `_toggle_validation_middleware()` |
| `_evaluator.py` | L7a 私有 | 编译后流程求值引擎：`_EvalContext`、`_RunSession`（11 种步骤求值器、无污染 `error_origins` 归因表与 `eval_root`）、路由/异常捕获匹配与动态子流 |
| `runner.py` | L7b 公开 | 6 项公开导出：`LocalRunner` 门面、`LocalExecutor` 及重导出 `LoggingMiddleware`、`RetryMiddleware`、`TimeoutMiddleware`、`default_middlewares` |
| `runtime.py` | L8 公开 | 不可变 `Runtime` 门面（`run`/`arun`/`run_with`/`arun_with`/`override`、`with rt:`、`anyio.run` 同步桥、防拆字符守卫）与 `current_runtime()` |
| `flow.py` | L9 公开 | 编排入口：`Flow[OutT]`（含惰性 `_compiled` 缓存、`run_with`/`arun_with` 与紧凑 `__repr__`）、`Node[P, R]`、`parallel`（至 6 分支精确元组重载）、`each`、`route`、`loop`、`safe`、`alias`、`custom_step`，底部集中承载 `@node` 与类型重载 |
| `__init__.py` | L10 公开 | 纯重导出层，精确维护 20 个顶层公开符号 |

## 测试文件清单

- `tests/conftest.py`：共享测试夹具与缓存清理
- `tests/_worker_fixtures.py`：跨进程序列化与子进程 Worker 测试辅助函数
- `tests/test_usecase_composition.py`：串联、预填参数、并行拆参、`each()`、`route()`、`loop()`、`alias()` + `.output`、动态子流
- `tests/test_usecase_concurrency.py`：并发限流、结构化取消、有界并发重入守卫、`anyio` 同步/异步桥接
- `tests/test_usecase_resilience.py`：`RetryPolicy`、单步超时、整条流程超时、异常兜底 `|`、`safe()` / `Result` / `ErrorRecord`、`FlowControlSignal`
- `tests/test_usecase_validation.py`：Pydantic v2 入出参校验、输出自愈重试、`clear_validation_cache`、局部类型注解降级
- `tests/test_usecase_plugins_spi.py`：4 协议插件、`default_middlewares(before_retry=..., per_attempt=...)`、`tags` 路由、`custom_step` + `ExtensionHandler`
- `tests/test_usecase_ir_and_contracts.py`：11 种步骤数据类不可变性、`StepPath` 可逆编解码、`structure_hash`、静态编译契约与无环 DAG 校验
- `tests/test_usecase_distributed_and_serialization.py`：跨进程序列化、`cloudpickle`、`NodeCall` 本地资源剥离、多进程 Worker 闭环
- `tests/test_docs_examples.py`：自动提取并执行 4 份 Markdown 文档中的全部 `python` 代码块（`-W error`）
- `tests/typecheck/public_api.py`：公开 API 与插件协议的 `mypy --strict` 类型推断回归用例

## 关键运行时不变式

- **显式单一有序中间件栈**：`default_middlewares(before_retry=(), per_attempt=(), *, validate=True)` 顺序为 `(*before_retry, RetryMiddleware(), *per_attempt, [PydanticValidationMiddleware()], TimeoutMiddleware())`。用户传 `middlewares=[...]` 完全接管，传 `validate=False` 关闭默认校验。
- **超时单一所有权**：`_evaluator._RunSession.eval_root`（由 `LocalRunner.arun` 调用）独占 `flow_timeout` 的外层 `anyio.CancelScope(deadline=...)`，`TimeoutMiddleware` 仅在单步超时更紧或无外层流超时时创建内层 `CancelScope(deadline=...)`，通过 `scope.cancelled_caught` 精确区分框架超时与业务 `TimeoutError`。
- **故障与控制流边界**：`FlowDefinitionError`、`FlowTimeoutError` 与 `FlowControlSignal(BaseException)` 永远穿透 `|` 与 `safe()`；5 类绝对不会重试的异常（`FlowDefinitionError`/`InputValidationError`/`FlowTimeoutError`/`RetryExhaustedError`/`UnexpectedAwaitableError`）即使写入 `retry_on` 或 `retry_if` 返回 `True` 也不生效；`_RunSession.error_origins` 与类式 `ContextVar` 守卫保证异常归因零对象突变（兼容 `@dataclass(frozen=True)` 自定义异常）。
- **纯公开稳定 API 与校验边界**：`src/streamlet/` 严格只调用 Python 标准库与 4 个核心依赖的公开稳定 API（零私有类名/模块名嗅探、零 `<locals>` 拆分与 typing-AST 重写）；运行时校验完全遵循 Pydantic v2 公开 `TypeAdapter` 契约，超出原生 `TypeAdapter` 支持范围的注解（如 `typing.Self`、含任意自定义对象字段的裸 `dataclass`/`TypedDict` 或无法解析的局部前向引用）会安全跳过校验而不中断执行，需严格校验自定义对象容器时请使用 `BaseModel` 或为 `dataclass`/`TypedDict` 声明 `__pydantic_config__`。
- **文档代码示例校验**：`tests/test_docs_examples.py` 自动执行 `README.md`、`docs/API参考.md`、`docs/插件开发指南.md` 与 `docs/核心架构设计文档.md` 中所有 ```` ```python ```` 代码块（纯签名展示块统一使用 ```` ```python compile-only ````）。修改文档后务必运行 `uv run --frozen pytest tests/test_docs_examples.py`。
