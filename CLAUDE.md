# CLAUDE.md

Streamlet v3 极简微内核架构与开发指南。核心架构不变量以 [docs/核心架构设计文档.md](docs/核心架构设计文档.md) 为唯一事实源（SSOT），公开签名以 [docs/API参考.md](docs/API参考.md) 为准。

## 验证命令与质量门禁（`uv + hatchling`）

```bash
uv lock --check && uv sync --group dev --extra pydantic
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
- `.pre-commit-config.yaml` 中所有质量门禁（`uv-lock-check`、`ruff-check`、`ruff-format`、`mypy`、`bandit`、`pytest`）均经由 `repo: local` + `uv run --frozen ...` 执行，确保本地与 CI 严格锁定同一 `uv.lock` 工具版本。
- CI 工作流 `.github/workflows/test.yml` 使用 `astral-sh/setup-uv@v5`、`uv sync --frozen --group dev --extra pydantic` 与独立零三方依赖隔离步，覆盖 Python `3.10`–`3.14`。

## 核心架构红线

1. **顶层导出锁定**：`streamlet.__all__` 严格保持 **15** 个公开符号（`Error`、`ErrorRecord`、`Flow`、`Node`、`Result`、`RetryPolicy`、`Runtime`、`StreamletError`、`WiringError`、`current_flow`、`loop`、`named`、`node`、`par`、`safe`）。
2. **Core 绝对零三方依赖**：`pyproject.toml` 中 `dependencies = []`；所有非 `ext/` 模块导入期 `sys.modules` 零非 stdlib 三方包。Pydantic 下沉为可选扩展 `streamlet-py[pydantic]`（`streamlet.ext.pydantic`）。
3. **严格无环模块 DAG（连 `TYPE_CHECKING` 亦零回边）**：
   `exceptions -> ir -> (context, compiler) -> spi -> (mermaid, runner, ext.pydantic) -> plugins -> runtime -> dsl -> __init__`。
   特别注意：`ext/pydantic.py` 严禁依赖 `runner.py`（`extract_subflow_expr` 位于 `ir.py`）。
4. **第一性原理、清晰可读与低复杂度**：遵循深模块、正交职责与 Google Python 可读性风格（显式清晰命名、多字段 dataclass 优先关键字构造、拒绝隐晦缩写或 `locals()`/`# noqa: E731` 技巧），保持全函数 `C901 <= 10`，优先用 `dict[type, Callable]` 分发表与扁平卫语句替代长分支链。

## 模块分层表

| 模块 | 职责 |
|---|---|
| `exceptions.py` | 8 个框架异常（`StreamletError` 体系）+ 2 个非故障控制流信号（`FlowControlSignal`、`FlowControlSignalGroup`），全员 pickle 安全 |
| `ir.py` | `FrozenDict`、11 冻结 AST（含 `ExtExpr`）、`NodeSpec`（含 `callable_ref` / `resolve_callable_ref`）、`RetryPolicy`、`OutputRef`、`Error`、`extract_subflow_expr`、`iter_children_with_segments`、单次转义双射 `StepPath`、`topology_digest`、`walk_expr` |
| `context.py` | `FlowContext`、`NodeContext`（pickle 安全）、`current_flow()`、`use_flow_context()` |
| `compiler.py` | 进程无关 `CompiledFlow`（纯 `StepPath` 索引 `resolved_refs`/`retained_paths`/`entry_paths`/`loop_repeat_modes`）、`PipeMode`、`ResolvedRef`、`compile_flow()`、`to_static_path()`、`validate_portable()` |
| `spi.py` | Tier 1 协议（`FlowRunner`、`ComposableFlowRunner`、`FlowCompiler`）、Tier 2 协议（`Executor`、`ValueHandle`、`ValueResolver`、`Middleware`、`Observer`、`ExtensionHandler`、`Plugin`）、`RuntimeComponents`、`RuntimeBuilder`、`NodeCall`、`ExtensionContext`、`Result`、`ErrorRecord`、6 种 `Event`、`run_node_callable[_sync]` |
| `mermaid.py` | `MermaidCompiler`（`FlowCompiler[str]`）与 `render_mermaid()` |
| `runner.py` | 默认 `FlowRunner` 实现 `InterpreterRunner`（含 `from_components()`）与共享 `await_with_timeout()` |
| `plugins.py` | 内置纯 stdlib 插件：`InterpreterRunner`、`LocalExecutor`、`LoggingObserver`、`LoggingPlugin`、`MermaidCompiler`、`RetryMiddleware`、`TimeoutMiddleware`、`render_mermaid` |
| `ext/pydantic.py` | 可选 Pydantic v2 插件：`PydanticPlugin`（注册于 `attempt` 槽位）、`PydanticValidationMiddleware`、`validate_value` |
| `runtime.py` | 不可变 `Runtime`（含 `with_()`、`components`、`with rt:`）与 `current_runtime()` |
| `dsl.py` | 声明式 DSL：`@node`、`Node[P, R]`、`Flow[OutT]`、`par`、`named`、`safe`、`loop`、`ext` |
| `__init__.py` | 纯重导出层，维护精确 15 个顶层公开符号 |

## 关键运行时不变式

- **零反射与跨进程序列化**：核心编译/运行绝不调用 `get_type_hints()` 或捕获栈帧；所有 IR/SPI/Context/Compiler 映射使用 `FrozenDict`（嵌套 `Mapping` 递归冻结、安全哈希，`NodeSpec.meta`/`ExtExpr.config` 深度冻结容器）；`NodeSpec.__reduce__` 仅在动态校验 `resolve_callable_ref(*callable_ref) is fn` 身份一致时走导入坐标，`__deepcopy__` 直接保留 `fn` 身份；`NodeCall.__reduce__` 剥离进程本地句柄并由远端 Worker 按 `timeout_s` 派生本地 `deadline_mono`。
- **中间件双槽位洋葱**：`builder.add_middleware(mw, *, stage="outer" | "attempt")`；`use_defaults=True` 顺序为 `outer -> RetryMiddleware -> attempt -> TimeoutMiddleware -> Executor.execute`（禁止重复挂载 `RetryMiddleware`/`TimeoutMiddleware`）；`PydanticPlugin` 挂载于 `attempt` 槽位支持 `OutputValidationError` 自愈重试。
- **故障与控制流边界**：`Catch`/`RetryPolicy` 拒绝非 `Exception` 的 `BaseException`；`FlowControlSignal` 绕过 `Catch`/`Safe`/`RetryMiddleware`，节点级与流级分别标记 `NodeStatus.SUSPENDED` / `FlowStatus.SUSPENDED`，`Par`/`Map` 按分支索引确定性聚合信号且信号优先于兄弟普通异常透传；`@node(void=True)` 与 `ExtExpr(pipe_out="empty")` 内部返回无管道哨兵避免覆写下游默认值。
- **Tier 1/2 组合**：实现 `ComposableFlowRunner.with_components(components)` 的外部运行器可复用 `Runtime` 装配的 Tier 2 组件；普通 `FlowRunner` 混用任何 Tier 2 选项（含 `resources`）立即抛 `WiringError`。

## 文档 SSOT 规则

- 核心设计契约文档：[docs/核心架构设计文档.md](docs/核心架构设计文档.md)（架构不变量、无环 DAG、两层 SPI 与控制流语义 SSOT）；公开接口参考：[docs/API参考.md](docs/API参考.md)。
- 变更公开签名、行为或架构契约时，同步更新 `docs/核心架构设计文档.md` 与 `docs/API参考.md`。
- `tests/test_docs_examples.py` 自动执行 `README.md` 与 `docs/API参考.md` 中所有 ```` ```python ```` 代码块（纯签名说明块统一使用 ```` ```signature ````）。修改文档后务必运行 `uv run --frozen pytest tests/test_docs_examples.py`。
