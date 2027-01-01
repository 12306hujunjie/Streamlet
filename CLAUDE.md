# CLAUDE.md

Streamlet 3.0（通用 Python 并发韧性流水线）仓库架构与开发指南。核心架构不变量以 [docs/核心架构设计文档.md](docs/核心架构设计文档.md) 为准，公开 API 以 [docs/API参考.md](docs/API参考.md) 为准，插件开发以 [docs/插件开发指南.md](docs/插件开发指南.md) 为准。

## 验证命令与质量门禁（`uv + hatchling`）

```bash
uv lock --check && uv sync --group dev
uv run --frozen ruff check src/ tests/
uv run --frozen ruff format --check src/ tests/
uv run --frozen mypy --strict src/ tests/typecheck/
uv run --frozen mypy --strict --python-version 3.10 src/ tests/typecheck/
uv run --frozen bandit -r src/streamlet -q
uv run --frozen pytest --cov=streamlet --cov-branch --cov-report=term-missing
uv run --frozen --no-dev --isolated python -B -W error -c "import streamlet; assert len(streamlet.__all__) == 17; print(streamlet.__version__)"
uv build                                          # 验证打包（提交前清理 dist/）
```

- 覆盖率门禁以 `pyproject.toml` 为唯一配置源（`[tool.coverage.run] branch = true`、`[tool.coverage.report] fail_under = 95`、`precision = 2`）。
- `mypy` 为 `strict = true`、`warn_unreachable = true`；`ruff` 采用 Google docstring 规范（行宽 88、双引号、mccabe `max-complexity = 15`，0 `# noqa`，不开启 `PLC0415`），`tests/` 下豁免 `D`/`F403`/`F405`/`B011`/`C901`。
- `bandit -r src/streamlet -q` 须保持 0 告警、0 `# nosec`；`src/` 下零 `asyncio`、`pydantic_core`、`typing_extensions`、`cloudpickle`、`<locals>`、`__tracebackhide__`、`# type: ignore`、`print(` 引用。
- `.pre-commit-config.yaml` 中所有质量门禁均经由 `repo: local` + `uv run --frozen ...` 执行；CI 工作流 `.github/workflows/test.yml` 覆盖 Python `3.10`–`3.14`。

## 核心架构红线

1. **顶层导出精确 17 个，去重子模块公开导出精确 45 个**：
   - `streamlet.__all__`（17）：`node`、`Node`、`Flow`、`Runtime`、`RetryPolicy`、`ErrorRecord`、`parallel`、`each`、`route`、`loop`、`current_context`、`RunState`、`StreamletError`、`FlowDefinitionError`、`InputValidationError`、`OutputValidationError`、`RoutingError`。
   - 每个符号有唯一归属模块（`nodes` 8 / `flow` 5 / `spec` 3 / `context` 4 / `exceptions` 9 / `storage` 2 / `executors` 3 / `plugins` 3 / `events` 6 / `runtime` 2 = 45）；仅 `streamlet/__init__.py` 与 `streamlet/nodes/__init__.py` 做 PEP 562 惰性再导出。
2. **仅 3 个内置轻量核心依赖**：
   - `anyio>=4.4.0`（结构化并发、原生 `CancelScope(deadline=...)` / `current_effective_deadline()` 超时、同步线程桥）；
   - `immutables>=0.21`（不可变 HAMT `Map`，O(1) 短路冻结）；
   - `pydantic>=2.11.7,<3`（按参数 `TypeAdapter` + `WeakKeyDictionary` 校验、冻结 dataclass JSON 往返）。
   - 已彻底移除 `cloudpickle`。
3. **20 文件微内核 + 固定叶子流水线**：
   - 叶子执行固定为：`Fallback → 用户 Middlewares → Retry(max_total) → Timeout → Validation → Executor`（全部为 `runtime._Run` 方法）；
   - 单次超时与 `max_total` 必须使用 `anyio.CancelScope(deadline=...)` + `scope.cancel_called` + 抛错前 `await anyio.lowlevel.checkpoint()`（绝不用 `anyio.fail_after`）；
   - `CheckpointMiddleware` 判断显式 store 必须使用 `is not None`（绝不写 `or`），且 `MemoryStore` 不定义 `__len__`；
   - `Flow` 仅保留 `run/arun`；显式选项（`run_id`/`flow_name`/`metadata`/`state=`）统一在 `Runtime.run_with/arun_with`；同调用链嵌套复用活跃 `run_id` 立即抛 `FlowDefinitionError`。
4. **4 条硬性导入规则与 2 个友元私有符号白名单**（由 `tests/test_usecase_ir_and_contracts.py` 强制校验）：
   - 包内一律写 `from streamlet.<module> import <name>`，禁止 `from streamlet import <子模块>` 与相对导入；
   - `streamlet/__init__.py` 与 `streamlet/nodes/__init__.py` 采用 PEP 562 惰性门面（`import importlib as _importlib`、`__getattr__`、`__dir__`、`__all__` 字面量 + `if TYPE_CHECKING:` 镜像导入），消灭 8 线程并发冷导入死锁；
   - 模块级导入图（`tree.body` + `TYPE_CHECKING`）构成严格 20 节点 DAG（0 环）；唯一允许的函数内包内局部导入为 `nodes/{base,node}.py` 的 `run/arun` 导入 `streamlet.runtime.current_runtime`；`TYPE_CHECKING` 块仅允许出现在两个惰性门面；
   - 跨模块友元私有符号白名单严格锁定仅 2 个：`streamlet.context._run_with_context` 与 `streamlet.context._control_scope`。私有 `_*.py` 与 `nodes/` 子模块不定义 `__all__`，整个 `nodes/` 包零 `Protocol`。

## 20 文件模块分层表（+ `py.typed`）

| 层级 | 模块 | 可见性 / 导出 | 职责 |
|---|---|---|---|
| L0 | `exceptions.py` | 公开（9） | 8 个框架异常 + 6 字段 `ErrorRecord`（`pydantic.dataclasses.dataclass` + `Field(exclude=True)`） |
| L1 | `_helpers.py` | 私有 | 冻结映射、节点路径、标量/标签校验、签名/async/generator/fallback 检查（支持 `partial`）、`attach_note` |
| L1 | `_concurrency.py` | 私有 | `run_indexed` 并发扇出与 `ExceptionGroup` 拆包 |
| L2 | `spec.py` | 公开（3） | `RetryPolicy`、`NodeSpec`（含 `validate: bool`、`.ref`）、`resolve_node_ref` |
| L2 | `storage.py` | 公开（2） | `StateStore` 协议 + `MemoryStore(max_namespaces=None)` |
| L2 | `_validation.py` | 私有 | 按参数 `TypeAdapter` + `WeakKeyDictionary` 校验引擎（支持 PEP 695 与单参数前向引用降级） |
| L3 | `context.py` | 公开（4） | `RunState`、`NodeCall`（10 公开字段）、扁平 `FlowContext`、`current_context` + 2 个友元私有函数 |
| L3 | `events.py` | 公开（6） | 10 种 `EventKind`、`FlowEvent`、`EventSink`、`NodeState`、`RunSnapshot`、`RunTracker(store)` |
| L3–L5 | `nodes/`（7 文件） | 公开（8） | `base.py`（`Flow`/`Sequence`/`EvalSession(ABC)`）、`node.py`、`parallel.py`、`each.py`、`route.py`、`loop.py`、`__init__.py`（PEP 562 惰性门面） |
| L4 | `executors.py` | 公开（3） | `NodeExecutor` 协议、`LocalExecutor`、`run_node_callable` |
| L4 | `plugins.py` | 公开（3） | `Middleware` 协议、`NextCall`、`CheckpointMiddleware` |
| L6 | `runtime.py` | 公开（2） | `Runtime`、`current_runtime`、`_Run(EvalSession)` 固定流水线与事件发射 |
| L6 | `flow.py` | 公开（5） | `node`、`parallel`（1–6 分支重载）、`each`、`route`、`loop` |
| L7 | `__init__.py` | 公开门面（17） | PEP 562 惰性门面，锁定 17 个顶层导出 |

- **文档代码示例校验**：`tests/test_docs_examples.py` 自动执行 `README.md`、`docs/API参考.md`、`docs/插件开发指南.md` 与 `docs/核心架构设计文档.md` 中所有 ```` ```python ```` 代码块（纯签名展示块使用 ```` ```python compile-only ````）。修改文档后务必运行 `uv run --frozen pytest tests/test_docs_examples.py`。
