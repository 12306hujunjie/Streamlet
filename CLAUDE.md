# CLAUDE.md

Streamlet v3 真正轻量微内核架构与开发指南。核心架构不变量以 [docs/核心架构设计文档.md](docs/核心架构设计文档.md) 为唯一事实源（SSOT），公开签名以 [docs/API参考.md](docs/API参考.md) 为准。

## 验证命令与质量门禁（`uv + hatchling`）

```bash
uv lock --check && uv sync --group dev
uv run --frozen ruff check src/ tests/
uv run --frozen ruff format --check src/ tests/
uv run --frozen mypy src/streamlet/ tests/typecheck/
uv run --frozen bandit -r src/
uv run --frozen pytest --cov=streamlet --cov-branch --cov-report=term-missing
uv run --frozen pytest tests/test_docs_examples.py
uv run --frozen --no-dev --isolated python -W error -c "import streamlet; print(len(streamlet.__all__))"
uv build                                          # 验证打包（提交前清理 dist/）
```

- 覆盖率门禁以 `pyproject.toml` 为 SSOT（`[tool.coverage.run] branch = true`、`[tool.coverage.report] fail_under = 95`、`precision = 2`）。
- `mypy` 为 `strict = true`、`warn_unreachable = true`；`ruff` 采用 Google docstring 规范（行宽 88、双引号、`C901 <= 10`），`tests/` 下豁免 `D`/`F403`/`F405`/`B011`/`C901`。
- `.pre-commit-config.yaml` 中所有质量门禁均经由 `repo: local` + `uv run --frozen ...` 执行，确保本地与 CI 严格锁定同一 `uv.lock` 工具版本。
- CI 工作流 `.github/workflows/test.yml` 使用 `astral-sh/setup-uv@v5`、`uv sync --frozen --group dev` 与独立 `--no-dev --isolated` 校验步，覆盖 Python `3.10`–`3.14`。

## 核心架构红线

1. **顶层导出锁定**：`streamlet.__all__` 严格保持 **19** 个公开符号（`Error`、`ErrorRecord`、`Flow`、`Node`、`OutputValidationError`、`Result`、`RetryPolicy`、`RoutingError`、`Runtime`、`StreamletError`、`WiringError`、`current_flow`、`each`、`loop`、`named`、`node`、`par`、`route`、`safe`）。
2. **4 个轻量进程内核心依赖（开箱即用好用优先）**：
   - `anyio>=4.4.0`（结构化并发 `create_task_group`/`CapacityLimiter`、统一超时 `fail_after`、同步线程桥 `to_thread.run_sync(..., abandon_on_cancel=True)`，兼容 `asyncio`/`trio`）；
   - `pydantic>=2.11.7,<3`（核心内置，默认开箱即带输入/输出校验与 `OutputValidationError` 自愈重试，同时作为显式中间件可替换/关闭）；
   - `immutables>=0.21`（不可变 HAMT `Map` 替代手写只读字典）；
   - `cloudpickle>=3.0.0`（跨进程序列化闭包、`lambda`、`__main__` 与 `@node`）。
   - 不引入 `tenacity`、`frozendict`、`attrs`、`structlog`、`opentelemetry-api`。
3. **严格无环模块 DAG（10 公开模块 + 4 内部私有模块，连 `TYPE_CHECKING` 亦零回边）**：
   `L0: (exceptions, _route_key) -> L1: _primitives -> L2: ir -> L3: compiler -> L4: (spi, mermaid) -> L5: (validation, _concurrency) -> L6: _middlewares -> L7: local -> L8: runtime -> L9: dsl -> L10: __init__`。
4. **第一性原理、清晰可读与低复杂度**：遵循深模块、正交职责与 Google Python 可读性风格（显式清晰命名、多字段 dataclass 优先关键字构造、拒绝隐晦缩写或 `locals()`/`# noqa: E731` 技巧），保持全函数 `C901 <= 10`。

## 模块分层表（10 公开模块 + 4 私有模块）

| 模块 | 层级 / 可见性 | 职责 |
|---|---|---|
| `exceptions.py` | L0 公开 | 9 个框架异常（`StreamletError` 体系，含 `RoutingError`）+ 1 个非故障控制流信号（`FlowControlSignal`），全员 pickle/cloudpickle 安全 |
| `_route_key.py` | L0 私有 | 零内部依赖 Route 键语义引擎：`contains_nan`、`route_key_equals`、`canonical_route_key`、`format_route_key` |
| `_primitives.py` | L1 私有 | 全仓共享底层零业务原语：`EMPTY_MAP`、冻结映射、数值/标签校验、签名绑定、异常组展平、重试资格判定、`ensure_exhaustive` |
| `ir.py` | L2 公开 | 27 纯净公开导出：`EMPTY_MAP`/`freeze_mapping`、11 冻结 AST（含 `ExtExpr`）、`NodeSpec`、`RetryPolicy`（`max_duration_s`）、`OutputRef`、`Error`、`extract_subflow_expr`、`iter_children_with_segments`、双射 `StepPath`、`topology_digest`、`walk_expr` |
| `compiler.py` | L3 公开 | 进程无关 `CompiledFlow`（`immutables.Map` 纯 `StepPath` 索引、`tags` 派生 `@property`）、`PipeMode`、`ResolvedRef`、`compile_flow()`、`to_static_path()` |
| `spi.py` | L4 公开 | 5 个正交 SPI 协议 + `ChildEvaluator`、`FlowContext`/`NodeContext`/`current_flow()`、`NodeCall`/`ExtensionContext`（均含 `remaining_timeout()`/`is_cancelled()`）、`Result`、`ErrorRecord`、`dumps`/`loads`、`run_node_callable[_sync]` |
| `mermaid.py` | L4 公开 | `MermaidCompiler`（`FlowCompiler[str]`）、`MermaidDirection` 与 `render_mermaid()` |
| `validation.py` | L5 公开 | 内置 Pydantic v2 中间件：`PydanticValidationMiddleware`（单次反射 + 弱引用零泄漏缓存、跳过动态子流与 PEP 563 一次性告警）、`validate_value`、`get_type_adapter`、`clear_adapter_cache` |
| `_concurrency.py` | L5 私有 | AnyIO 并发与取消基础设施：单层 `_AttemptCancelEvent`、取消作用域栈、有界重入守卫、`_run_parallel` |
| `_middlewares.py` | L6 私有 | 3 个通用内置中间件（`TimeoutMiddleware`、`RetryMiddleware`、`LoggingMiddleware`）、`default_middlewares()` 与 `_toggle_validation_middleware()`（零依赖 `LocalRunner` 与 AST） |
| `local.py` | L7 公开 | 6 项公开导出：`LocalRunner`（含有界并发重入守卫与动态子流组合指纹）、`LocalExecutor` 及重导出 4 个中间件公开符号 |
| `runtime.py` | L8 公开 | 极薄不可变 `Runtime` 门面（托管 `FlowRunner` 或便捷构造 `LocalRunner`，`with_()`、`with rt:`、`anyio.run` 同步桥、提前物化默认 `run_id`/`flow_name`）与 `current_runtime()` |
| `dsl.py` | L9 公开 | 声明式 DSL：`@node`、`Node[P, R]`、`Flow[OutT]`、`par`、`each`、`route`、`named`、`safe`、`loop`、`ext` |
| `__init__.py` | L10 公开 | 纯重导出层，维护精确 19 个顶层公开符号 |

## 关键运行时不变式

- **显式单一有序中间件列表**：默认开箱 `default_middlewares(outer=(), attempt=(), *, validate=True)` 顺序为 `(*outer, RetryMiddleware(), *attempt, [PydanticValidationMiddleware()], TimeoutMiddleware())`。用户传入 `middlewares=[...]` 完全接管，传入 `validate=False` 可关闭默认 Pydantic 校验。
- **统一可观测性**：取消 `Observer` 协议与事件 DTO；节点级可观测性统一由 `Middleware` 承担（支持 OpenTelemetry `with span:` 上下文传播及内置 `LoggingMiddleware`），流级可观测性由标准 Python 组合包装 `LocalRunner` 的 `FlowRunner` 承担。
- **故障与控制流边界**：`Catch`/`RetryPolicy` 拒绝非 `Exception` 的 `BaseException`；`FlowControlSignal(BaseException)` 绕过 `Catch`/`Safe`/`RetryMiddleware` 且在 `Par`/`Map` `anyio` 任务组中优先解包穿透；`anyio.fail_after` 通过 `scope.cancelled_caught` 精确区分框架超时与业务自身 `TimeoutError`。
- **外部组合**：Tier 1 `FlowRunner` 直接用标准 Python 组合包装 `LocalRunner`；向 `Runtime(runner=...)` 混传本地参数立即抛 `WiringError`。

## 文档 SSOT 规则

- 核心设计契约文档：[docs/核心架构设计文档.md](docs/核心架构设计文档.md)；公开接口参考：[docs/API参考.md](docs/API参考.md)；扩展插件实战：[docs/插件开发指南.md](docs/插件开发指南.md)。
- `tests/test_docs_examples.py` 自动执行 `README.md`、`docs/API参考.md`、`docs/插件开发指南.md` 与 `docs/核心架构设计文档.md` 中所有 ```` ```python ```` 代码块（纯签名说明块统一使用 ```` ```signature ````）。修改文档后务必运行 `uv run --frozen pytest tests/test_docs_examples.py`。
