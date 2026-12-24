# CLAUDE.md

Streamlet v2 微内核架构与开发指南。公共接口与契约以 [docs/API参考.md](docs/API参考.md) 为唯一事实源（SSOT）。

## 验证命令与质量门禁

```bash
pdm lock --check && pdm install -G dev
pdm run ruff check src/ tests/
pdm run ruff format --check src/ tests/
pdm run mypy src/streamlet/ tests/typecheck/
pdm run mypy --python-version 3.14 src/streamlet/ tests/typecheck/
pdm run bandit -r src/
pdm run pytest tests/ --cov=src/streamlet --cov-report=term-missing
pdm run pytest tests/test_docs_examples.py
pdm build                                         # 验证打包（提交前清理 dist/）
```

- 覆盖率门禁以 `pyproject.toml` 为 SSOT（`[tool.coverage.run] branch = true`、`[tool.coverage.report] fail_under = 95`、`precision = 2`）。
- `mypy` 为 `strict = true`、`warn_unreachable = true`；`ruff` 采用 Google docstring 规范（行宽 88、双引号），`tests/` 下豁免 `D`/`F403`/`F405`/`B011`。
- `.pre-commit-config.yaml` 中 `ruff-format` 仅匹配 `types_or: [python, pyi, jupyter]`（不对 Markdown 运行格式化）。
- CI 工作流 `.github/workflows/test.yml` 使用 `pdm sync -G dev --clean`，覆盖 Python `3.10`–`3.14`。

## 模块分层 DAG

严格无环依赖顺序：`exceptions -> retry -> ir -> plugins -> wiring -> engine -> flow -> __init__`。

| 模块 | 职责 |
|------|------|
| `exceptions.py` | 6 个框架异常层次（`StreamletError` 基类、`retryable=False`、`__reduce__` pickle 安全） |
| `retry.py` | `RetryPolicy`、数值校验与 `tenacity>=9.0.0` 等待/重试构建器 |
| `ir.py` | `Depends(eq=False)`、`Result[T]`、不可变 `FlowGraph`/`GraphNode`/`GraphEdge`、内部纯 DAG IR、`lru_cache(1024)` `TypeAdapter` 构建、Py 3.10–3.14 注解解析、`inspect.Signature.bind` 合并、`normalize_tags` |
| `plugins.py` | 精确 **21** 个扩展 SPI 导出（Protocols、DTOs、`InMemoryStore`、`LocalWorker`、`ValidationMiddleware`、`TimeoutMiddleware`、`RetryMiddleware`、`LoggingPlugin`、`render_mermaid`） |
| `wiring.py` | 纯结构化三规则 DAG 装配编译器（`step(k=v)`、`Depends` 二阶段解析、`>>` 元数装配与容器聚合、`FallbackVertex` 边界装配） |
| `engine.py` | Flask 式微内核 `Engine`、4 标准槽位、洋葱链、SSA 单次写入键、解耦 `frame_inputs`/`node_artifacts`/`_PipeValue`/`fallback_error` |
| `flow.py` | 薄声明式 DSL 入口：`@node`、`Node[P, R]`、`Flow[OutT]`、`safe`、`loop`、1 帧 `<locals>` 捕获 |
| `__init__.py` | 纯重导出层，维护精确 **15** 个 `__all__` 顶层公开符号 |
| `py.typed` | PEP 561 类型声明标记 |

```mermaid
flowchart TD
    init["__init__.py"] --> flow["flow.py"]
    init --> engine["engine.py"]
    init --> ir["ir.py"]
    init --> retry["retry.py"]
    init --> exceptions["exceptions.py"]
    flow --> engine
    flow --> wiring["wiring.py"]
    flow --> plugins["plugins.py"]
    flow --> ir
    flow --> retry
    flow --> exceptions
    engine --> wiring
    engine --> plugins
    engine --> ir
    engine --> retry
    engine --> exceptions
    wiring --> ir
    wiring --> exceptions
    plugins --> ir
    plugins --> retry
    plugins --> exceptions
    ir --> retry
    ir --> exceptions
```

- 仅允许两处 `TYPE_CHECKING` 反向引用：`plugins.py -> engine.Engine`、`engine.py -> flow.{Flow, Node}`。

## 7 项编码原则与工程约束

1. **不必做的不做**：删除死代码与推测性防御，不做范围外脚手架。
2. **成熟库优先**：复用 `pydantic>=2.11.7`、`tenacity>=9.0.0` 与 Python 标准库（如 `inspect.Signature.bind`、`functools.lru_cache`、`graphlib.TopologicalSorter`）。
3. **对外接口简单稳定**：严格保持顶层 `15` + `streamlet.plugins` `21` 导出。
4. **严格职责边界**：只承诺并实现本库职责内的接口与语义。
5. **SOLID 与 Clean Code（务实少分支）**：优先使用 `dict[type, Callable]` 分发表、组合与扁平早返回卫语句替代长 `if/elif/else` 阶梯（目标 `C901 <= 10`）；禁止为了少写 `if` 引入晦涩黑魔法（保留 `mypy --warn-unreachable` 必需的 `sys.version_info` 分支）。
6. **遵循 Google Python 最佳实践**。
7. **尊重依赖库最佳实践**：先验证库真实契约（如 Tenacity 9.2.1 退避行为、Pydantic `TypeAdapter` 缓存与 `type-adapter-config-unused`），不重复造轮子。

## 三方类型职责边界

- **静态检查** -> `mypy` / `pyright`（`Node[P, R]`、`Flow[OutT]`）。
- **运行期校验与类型转换** -> `ValidationMiddleware`（Pydantic `TypeAdapter`，`lru_cache(1024)` 负缓存；`use_defaults=False` 时跳过）。
- **核心 `wiring.py`** -> 纯结构化 DAG、参数元数与 `Depends` 装配（禁止重新引入手写 PEP-484 子类型推导器）。

## 关键运行时与安全不变式

- **唯一声明式绑定入口**：`step(k=v)`；全链路拒绝 `functools.partial`（`TypeError`）。仅当 `"<locals>" in getattr(fn, "__qualname__", "")` 且存在未解析注解时捕获至多 1 层直接调用帧。
- **SSA 存储键与零隐式 `deepcopy`**：`ArtifactStore` 写入键为 `f"{next(runtime.artifact_seq)}:{vertex_id}:{name}"`；节点不得原地修改共享输入。
- **中间件洋葱与 `use_defaults`**：默认顺序 `FIFO custom -> ValidationMiddleware -> TimeoutMiddleware -> RetryMiddleware -> Worker.execute`，`store.put` 严格在洋葱外；`use_defaults=True` 拒绝重复内置 `RetryMiddleware`；`use_defaults=False` 跳过默认三件套。
- **Worker 路由**：无标签任务总是路由至 `default_worker`；`add_worker(worker, tags=None)` 在 `tags is None` 时读取 `worker.tags`（显式传入空可迭代对象如 `tags=[]` 抛 `ValueError`）；`normalize_tags` 不自动 `.strip()`。
- **Tenacity 重试与超时**：`max_delay == 0.0` 或（`initial_delay == 0.0` 且 `jitter == 0.0`）时短路返回 `wait_none()`；`jitter == 0.0` 时直接返回 `wait_fixed(min(...))` 或 `wait_exponential(..., max=max_delay)`；仅当 `jitter > 0.0` 且 `max_delay > 0.0` 时以 `_CappedWait` 严格封顶；`retryable=False`、`BaseException` 与已置位 `cancel_event` 绝不重试；同步超时走守护线程 + `copy_context` + 每任务独立 `cancel_event`；Py 3.11+ 用 `asyncio.timeout`，Py 3.10 回退不得吞掉外部 `CancelledError`；同步返回 awaitable 关闭协程后抛非重试 `TypeError`。
- **Observer 与异常**：`Observer` 异常隔离，`on_flow_end` 在双取消下保证全部观察者收尾；6 个异常类全部实现 `__reduce__`；`Result.error` JSON 往返仅用 `streamlet.exceptions` + `builtins` 白名单。
- **容器封装与 `max_steps`**：`ScopeVertex` / 非管道 `LoopVertex` 清空 `fallback_primary_entry`（保持子流默认独立性）但保留外层 `fallback_error`；`Engine.max_steps` 仅计数 `loop` 迭代与动态子流展开。

## 文档 SSOT 规则

- **API 唯一事实源**：新增或变更公开签名、字段、默认值与行为时，同步更新 `docs/API参考.md`；`README.md` 与 `CLAUDE.md` 仅保留概览与索引，避免重复抄录字段表。
- **可执行文档示例**：`tests/test_docs_examples.py` 自动执行 `README.md` 与 `docs/API参考.md` 中所有 ```` ```python ```` 代码块（非可执行签名块统一使用 ```` ```signature ````）。修改文档后务必运行 `pdm run pytest tests/test_docs_examples.py`。
