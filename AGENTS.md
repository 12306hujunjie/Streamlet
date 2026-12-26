# AGENTS.md

Streamlet v3 微内核架构与开发指南。核心架构、不变量与 SPI 契约以 [docs/核心架构设计文档.md](docs/核心架构设计文档.md) 为唯一事实源（SSOT）。

## 环境管理与质量门禁（`uv`）

本项目统一使用 **`uv`** 管理虚拟环境、依赖锁定与打包（Python `3.10`–`3.14`）：

```bash
uv lock --check && uv sync --locked --dev
uv run ruff check src/ tests/
uv run ruff format --check src/ tests/
uv run mypy src/streamlet/ tests/typecheck/
uv run mypy --python-version 3.14 src/streamlet/ tests/typecheck/
uv run bandit -r src/
uv run pytest tests/ --cov=src/streamlet --cov-report=term-missing
uv build                                          # 验证打包（提交前清理 dist/）
```

- 覆盖率与测试门禁以 [pyproject.toml](pyproject.toml) 为 SSOT（`branch = true`、`fail_under = 95`、`precision = 2`、`addopts = "-v --tb=short -W error"`）。
- `mypy` 启用 `strict = true`、`warn_unreachable = true`；`ruff` 采用 Google docstring 风格（行宽 88、双引号、圈复杂度 `C901 <= 10`），`tests/` 下豁免 `D`/`F403`/`F405`/`B011`/`C901`。
- `.pre-commit-config.yaml` 中 `ruff-format` 仅匹配 `types_or: [python, pyi, jupyter]`（不对 Markdown 运行格式化）。
- CI 工作流 [.github/workflows/test.yml](.github/workflows/test.yml) 使用 `uv sync --locked --dev`，覆盖 Python `3.10`–`3.14`。

## 模块分层与严格无环依赖（含 `TYPE_CHECKING` 零回边）

核心依赖仅允许 `pydantic>=2.11.7,<3` 与 `anyio>=4.0.0`（无 `tenacity`）。模块严格分层：

| 层级 | 模块 | 职责与导入边界 |
|---|---|---|
| **L0 基座** | `exceptions.py` | 12 个框架异常（`StreamletError` + `__reduce__` + `retryable=False`）与 `PauseToken`；纯 stdlib，零内部依赖 |
| **L1 微内核** | `context.py`、`ast.py`、`mermaid.py`、`spi.py`、`validator.py`、`evaluator.py` | 11 冻结 AST、`NodeSpec`、确定性双射转义 `step_path`、`topology_digest`、`render_mermaid`、5 条 SPI + `Codec` + 全部纯 stdlib DTO、`CompiledFlow`、`validate_portable()`、纯异步求值器；**严禁导入第三方库及 `threading`/`uuid`/`random`/`logging`/`asyncio`（AST 扫描禁导 `time`）** |
| **L2 默认实现** | `checkpointer.py`、`validation.py`、`codec.py`、`worker.py`、`local_backend.py` | `InMemoryCheckpointer`、Pydantic `TypeAdapter` 缓存、`JsonCodec` 白名单编解码、`run_step_fn`（严格零 `anyio`）、`LocalBackend`（`anyio` + 内置退避循环 + `shield`） |
| **L3 表层 API** | `runtime.py`、`dsl.py`、`__init__.py` | 8 参数不可变 `Runtime`、零方法链声明式 DSL（`@node` 返回 `Node[P, R]`）、100% PEP 562 `__getattr__` 惰性导出；**导入期保持 100% 纯 stdlib**，仅执行默认路径时惰性加载 L2 |

严格无环顺序：`exceptions -> context / ast -> mermaid / spi -> validator -> evaluator -> checkpointer / validation / codec / worker / local_backend -> runtime -> dsl -> __init__`。

## 编码原则与关键工程不变式

1. **遵循 Google Python 最佳实践**：短平快早返回、表驱动分发（保持 `C901 <= 10`）、清晰 Google docstring、拒绝推测性防御与死代码。
2. **微内核极薄、扩展靠 SPI**：v3.0 只实现最小闭环；分布式后端、持久化数据库、进程池、标签路由与 OTel 等均留作外围插件/适配器，严禁在内核留私有 `ContextVar` 后门。
3. **零反射静态装配**：AST 与求值器物理禁止调用 `get_type_hints()` 与栈帧捕获；`@node(void=True)` 先校验返回注解（若有）再清空管道，不读 `-> None` 驱动控制流。
4. **单机与分布式语义一致**：`Catch` 注入的 `Error` 与 `safe()` 的 `Result.error` 统一为 `ErrorRecord`；`@node(timeout=T)` 为单次尝试超时，`RetryPolicy(max_duration=...)` 管重试总时限，`flow_timeout` 管整条流截止。
5. **跨 Python 3.10–3.14 坑位防线**：
   - 不用 `weakref_slot=True`（3.11+）与 `except*` 语法；展开异常组用鸭子类型辅助函数（避免 Py 3.12+ 下 `mypy --python-version 3.10` 报 `exceptiongroup` 缺失）；
   - Py 3.14 下向 `inspect.signature` 传 `annotation_format=annotationlib.Format.FORWARDREF`；
   - `TypeAdapter` 不对 `BaseModel`/`TypedDict` 传 `config=...`（避免 `-W error` 触发 `type-adapter-config-unused`）；
   - `anyio.to_thread.run_sync(..., abandon_on_cancel=True)` 配合每尝试独立 `threading.Event` 实现合作式 `is_cancelled()`。
6. **文档 SSOT 规则**：公开 API、核心不变量与 SPI 契约变更须同步更新 [docs/核心架构设计文档.md](docs/核心架构设计文档.md)（及后续 `docs/API参考.md`），文档代码块由 `tests/test_docs_examples.py` 自动校验。
