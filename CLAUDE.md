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
   - `pydantic>=2.11.7,<3`（内置开箱输入/输出校验，支持 `OutputValidationError` 自愈重试，可替换或通过 `Runtime(validate=False)` 关闭）；
   - `immutables>=0.21`（不可变 HAMT `Map`）；
   - `cloudpickle>=3.0.0`（跨进程序列化闭包、`lambda`、`__main__` 与 `@node`）。
   - 不引入 `tenacity`、`frozendict`、`attrs`、`structlog`、`opentelemetry-api`。
3. **严格无环 42 文件反转分层 DAG（6 顶层公开核心 + 9 文件纯净 `nodes/` 包 + 5 个 1 对 1 对称扩展包 22 文件 + 5 私有底层积木，含 `TYPE_CHECKING`、函数内局部导入与根 `__init__` 零回边）**：
   `L0: exceptions -> L1a: _helpers -> L1b: _node_path -> L1c: spec -> L2a: (serializers/{protocol, cloudpickle, json}, storage/{protocol, memory}) -> L2b: (_context, serializers/__init__, storage/__init__) -> L2c: _session -> L3: _concurrency -> L4: nodes/{base -> {node, sequence, parallel, each, route, loop} -> tree -> __init__} -> L4e: flow -> L5: (compiler, executors/{protocol, local -> __init__}) -> L6: plugins/{protocol, fallback, validation, timeout, retry, logging, tracker, checkpoint -> __init__} -> L7: runners/{protocol -> local -> __init__} -> L8: runtime -> L9: __init__`。
4. **6 个纯正交控制流节点 + `Node(fallback=...)` + `ctx.state`**：
   - 全库只保留 6 个不可再简的纯控制流节点：`Node`（仅保留 `name` + 自动只读函数定位 `spec.ref`，支持 `.with_name(...)`、`.with_fallback(...)`，暴露完整 `.fn`/`.name`/`.tags`/`.retry`/`.timeout`/`.discard_output`/`.metadata`/`.fallback` 属性面）、`Sequence`（`>>`）、`Parallel`（`parallel`）、`Each`（`each`）、`Route`（`route`、`RouteKey = str | int | bool | Enum`）、`Loop`（`loop`）；封闭联合 `AnyNode`、`NODE_TYPES`；`CompiledFlow.node_specs` 按 `NodePath` 索引（与 `pipe_modes` 对称）；
   - 节点级容错统一由 `NodeSpec.fallback` + `FallbackMiddleware`（最外层）承担；
   - 跨步数据共享统一由 `ctx.state`（`RunState`，底层统一 `StateStore`，命名空间 `state:{run_id}`）承担。
5. **5 个 1 对 1 对称扩展包（全部单数 `protocol.py`）与纯依赖倒置（DIP）**：
   - `serializers/`（4 文件，5 导出）↔ `Serializer`：`CloudPickleSerializer`、`JsonSerializer`、`dumps`、`loads`；
   - `storage/`（3 文件，2 导出，纯 stdlib）↔ `StateStore`：`MemoryStore`（统一支撑 `ctx.state`、`RunTrackerMiddleware`、`CheckpointMiddleware`）；
   - `executors/`（3 文件，6 导出）↔ `NodeExecutor`：`LocalExecutor`、`NodeCall`、`run_node_callable`、`run_node_callable_sync`、`resolve_node_ref`（支持 `"*"` 通配 tag 路由）；
   - `plugins/`（9 文件，19 导出）↔ `Middleware`（`plugins/protocol.py` 仅定义 `Middleware`）：上下文/`RunState`/信封与调用原语、5 个核心内置中间件（`FallbackMiddleware`、`RetryMiddleware`、`PydanticValidationMiddleware`、`TimeoutMiddleware`、`LoggingMiddleware`），以及 2 个严格默认不加载且默认共享 `Runtime.store` 的按需有状态插件（`RunTrackerMiddleware`/`NodeState`/`NodeStatus` 与 `CheckpointMiddleware`）；
   - `runners/`（3 文件，2 导出，纯 DIP）↔ `FlowRunner`：`LocalRunner`（零导入任何具体中间件类、`MemoryStore` 或 `CloudPickleSerializer`，仅依赖 `NodeExecutor`/`Middleware`/`StateStore`/`Serializer` 协议）；
   - `runtime.py`（L8，3 导出：`Runtime`、`current_runtime`、`default_middlewares`）是全库唯一装配默认实现（`LocalRunner`、`LocalExecutor`、`MemoryStore`、`CloudPickleSerializer`、核心中间件栈）的 Composition Root。
6. **Newspaper Order（自上而下阅读顺序）与低复杂度**：每个模块顶部先放主公开入口（`__all__` 置底），底部沉淀私有辅助函数，全源码保持 `C901 <= 15`。

## 模块分层表（42 文件 + `py.typed`：6 顶层公开 + 9 文件 `nodes/` 包 + 5 扩展包 22 文件 + 5 私有积木）

| 模块 | 层级 / 可见性 | 职责 |
|---|---|---|
| `exceptions.py` | L0 公开 | 8 个框架异常（`NodeTimeoutError.timeout` 统一命名）+ `FlowControlSignal` + `ErrorRecord`（含 `to_dict`/`from_dict` JSON 编解码、`attempts`、`exception` 与序列化剥离 `__reduce__`），共 10 导出，全员 pickle/cloudpickle 安全 |
| `_helpers.py` | L1a 私有 | 全仓共享基础工具：`EMPTY_MAPPING`、冻结映射、`qualified_name`、数值/标签校验、签名检查、`validate_fallback_arity`、异常分析与 `attach_streamlet_note` |
| `_node_path.py` | L1b 私有 | 节点路径编解码与静态化（`NodePath`/`format_node_path`/`parse_node_path`/`to_static_path`，`Each` 对齐为 `e{i}`/`e*`）、6 节点规范路径段构造器、节点字段深冻结与异常类型校验 |
| `spec.py` | L1c 公开 | 5 项公开导出：`RetryPolicy`、`NodeSpec`（无 `id`、`timeout` 统一命名、只读 `.ref`、拒绝 `"*"` 通配 tag、`fallback` 校验与 `(module, qualname)` 引用序列化 `__reduce__`）、`resolve_node_ref`、`EMPTY_MAPPING`（单一来源）、`NodePath` |
| `serializers/` | L2 公开序列化包 | 4 文件序列化包（L2a `protocol.py`/`cloudpickle.py`/`json.py` 彼此 0 互引，L2b `__init__.py` 精确 5 导出）：`Serializer`、`CloudPickleSerializer`、`JsonSerializer` 与默认 `dumps`/`loads` |
| `storage/` | L2 公开存储包 | 3 文件纯 stdlib 存储包（L2a `protocol.py`/`memory.py` 彼此 0 互引，L2b `__init__.py` 精确 2 导出）：`StateStore`（5 方法异步协议）与 `MemoryStore`（线程安全有界 LRU 默认实现） |
| `_context.py` | L2b 私有 | `RunState`（`state:{run_id}` 命名空间，async 方法 + AnyIO 线程桥 / 独立同步线程 `anyio.run` 回退）、`FlowContext`（暴露 `.state`）、`NodeContext`、`NodeCall`（`timeout`）、`NextCall`、`use_flow_context`、`current_context()`、`run_node_callable`（同步自动 offload 到工作线程）/`run_node_callable_sync` 与嵌套尝试计数追踪 |
| `_session.py` | L2c 私有 | 内部求值会话协议与钩子层：`EvalContext`、极简 `RunSession` 协议（1 方法 `run_leaf` + 1 属性 `concurrency`）、`_RuntimeFacade`、`register_hooks`/`get_runtime`/`get_compile_hook` |
| `_concurrency.py` | L3 私有 | AnyIO 并发与取消基础设施：`_run_parallel`、`_run_indexed_pool`、`_ScopedCancelEvent`、类式零突变 `ContextVar` 守卫与有界并发重入守卫 |
| `nodes/` | L4 公开节点包 | 9 文件纯净节点树包（0 `Protocol`，精确 22 公开导出）：L4a `base.py`（`Flow[OutT_co]`/`PipeMode`/`CompiledFlow`，`node_specs: Mapping[NodePath, NodeSpec]`）→ L4b 一类一文件 6 节点（`node`/`sequence`/`parallel`/`each`/`route`/`loop`，彼此 0 互引）→ L4c `tree.py`（`AnyNode`/`NODE_TYPES`/`walk_nodes`/`iter_children_with_segments`/`structure_hash`/`default_flow_name`）→ L4d `__init__.py` |
| `flow.py` | L4e 公开 | 7 项公开导出：重导出 `Flow`/`Node`，提供 4 个组合构建器（`parallel`/`each`/`route`/`loop`）与支持 `fallback` 的完整 `@node` 重载 |
| `compiler.py` | L5 公开 | 4 项公开导出：`CompiledFlow`/`PipeMode`/`to_static_path`/`compile_flow()` 与纯值 `_CachedPlan`；两处 `match node:` 对 6 节点做 `NoReturn` 静态穷尽检查 |
| `executors/` | L5 公开执行器包 | 3 文件执行器包（精确 6 导出）：`NodeExecutor`、`LocalExecutor`、`NodeCall`、`run_node_callable`、`run_node_callable_sync`、`resolve_node_ref` |
| `plugins/` | L6 公开插件包 | 9 文件无环插件包（8 个 L6a 子模块彼此 0 互引，`protocol.py` 仅定义 `Middleware`，L6b `__init__.py` 精确 19 导出）：`Middleware`、`NextCall`、`RunState`/上下文/`NodeCall`/调用原语、5 个核心内置中间件（`FallbackMiddleware`、`RetryMiddleware`、`PydanticValidationMiddleware`、`TimeoutMiddleware`、`LoggingMiddleware`）与 2 个按需有状态中间件（`RunTrackerMiddleware`/`NodeState`/`NodeStatus`、`CheckpointMiddleware`，均默认共享 `Runtime.store`，仅依赖 `storage.protocol`） |
| `runners/` | L7 公开运行器包 | 3 文件纯 DIP 运行器包（精确 2 导出）：`FlowRunner`、`LocalRunner`（零导入具体中间件、`MemoryStore` 或 `CloudPickleSerializer`；支持 `"*"` 通配 tag 路由与动态子流编译缓存复用）与实现 1+1 `RunSession` 的 `_LocalRunSession` |
| `runtime.py` | L8 公开总入口 | 3 项公开导出（Composition Root）：`Runtime`（含 `store=`/`serializer=` 与只读 `.store`/`.serializer`）、`current_runtime()`、`default_middlewares()` 与有界身份弱引用缓存 `_WeakFlowCache(maxsize=4096)` |
| `__init__.py` | L9 公开 | 纯重导出层，直接从 `_context` 导入 `RunState`/`current_context`，精确维护 17 个顶层公开符号 |

## 测试文件清单

- `tests/conftest.py`：共享测试夹具与缓存清理
- `tests/_worker_fixtures.py`：跨进程序列化、带 `fallback`/`with_name`/`ctx.state` 的子进程 Worker 夹具
- `tests/test_usecase_composition.py`：6 节点编排、`.with_name()`、并行拆参、`each()`、`route()`、`loop()`、动态子流
- `tests/test_usecase_concurrency.py`：并发限流、结构化取消、`parallel` 部分失败、有界并发重入守卫、`Runtime(store=...)`
- `tests/test_usecase_resilience.py`：`@node(fallback=...)`/`.with_fallback(...)`、`FallbackMiddleware`、`RetryPolicy`、单步超时、外部取消传播、0 GC 泄漏、`FlowControlSignal`
- `tests/test_usecase_validation.py`：Pydantic v2 入出参校验、输出自愈重试、惰性迭代器类型探测、局部类型注解降级、递归懒迭代器包装
- `tests/test_usecase_plugins_spi.py`：中间件栈、`default_middlewares(before_retry=..., per_attempt=...)`、`tags` 路由、`FlowRunner` 包装与 `MockExecutor` 测试配方
- `tests/test_usecase_storage_plugins.py`：`RunState`（`ctx.state` async/sync、并发共享、子流隔离、主线程误调保护、5,000 次 LRU 有界驱逐）、`Serializer`、`StateStore`/`MemoryStore`、`RunTrackerMiddleware`、`CheckpointMiddleware`
- `tests/test_usecase_ir_and_contracts.py`：6 核心节点不可变性、`NodePath` 可逆编解码、`RouteKey` 标量校验、`structure_hash`、`_WeakFlowCache` 零 GC 泄漏、`nodes/` 9 文件零 `Protocol` 守卫、42 文件无环 DAG、纯 DIP 守卫、42/42 冷导入与纯度守卫
- `tests/test_usecase_distributed_and_serialization.py`：跨进程序列化、`cloudpickle`、`Node(fallback=...)`/`.with_name(...)` 跨 `spawn` 进程往返、4 组 `PYTHONHASHSEED` 哈希一致性
- `tests/test_docs_examples.py`：自动提取并执行 4 份 Markdown 文档中的全部 `python` 代码块（`-W error`）
- `tests/typecheck/public_api.py`：17 个顶层导出、`Node.with_name`/`with_fallback`/`@node(fallback=...)`、`RunState`、5 大扩展包协议与 6 节点 `AnyNode` 穷尽检查的 `mypy --strict` 回归用例

## 关键运行时不变式

- **显式单一有序中间件栈（纯 DIP 装配）**：`runtime.default_middlewares(before_retry=(), per_attempt=(), *, validate=True)` 顺序为 `(*before_retry, FallbackMiddleware(), RetryMiddleware(), *per_attempt, [PydanticValidationMiddleware()], TimeoutMiddleware())`（严格只含核心中间件，绝不默认加载 `RunTrackerMiddleware` 或 `CheckpointMiddleware`）。`runners/local.py` 零导入具体中间件、`MemoryStore` 或 `CloudPickleSerializer`，由 `Runtime` 唯一装配注入。
- **节点容错与取消边界**：`FallbackMiddleware` 仅捕获 `Exception`（且透传 `FlowDefinitionError`），绝不吞 `BaseException` / `anyio.get_cancelled_exc_class()` / `FlowControlSignal`；同步 `fallback` 走 `anyio.to_thread.run_sync` 绝不阻塞事件循环；`fallback` 返回值不受主节点输出校验误杀；`fallback` 自身抛出的异常直接向上传播。
- **单步超时与外部取消边界**：`TimeoutMiddleware` 独占单次尝试的 `anyio.CancelScope(deadline=...)` 并抛出 `NodeTimeoutError`；整条异步流总超时交由外层标准 `anyio.fail_after(...)` / `asyncio.wait_for(...)` 处理。
- **`ctx.state` 命名空间隔离与同步桥**：`RunState` 使用独立命名空间 `state:{run_id}` 调用注入的 `StateStore`（与 `trace:{run_id}` / `checkpoint:{run_id}` 零冲突）；同一 `run` 内的 `parallel`/`each`/静态与返回型动态子流共享同一 `ctx.state`，而节点内显式 `await subflow.arun(...)` 开启新 `run_id` 拥有独立 `ctx.state`；同步方法在 AnyIO 工作线程走 `anyio.from_thread.run(...)`，在独立同步远程 Worker 线程自动回退 `anyio.run(...)`，在事件循环主线程误调 `*_sync` 立即抛清晰 `RuntimeError`。
- **文档代码示例校验**：`tests/test_docs_examples.py` 自动执行 `README.md`、`docs/API参考.md`、`docs/插件开发指南.md` 与 `docs/核心架构设计文档.md` 中所有 ```` ```python ```` 代码块（纯签名展示块统一使用 ```` ```python compile-only ````）。修改文档后务必运行 `uv run --frozen pytest tests/test_docs_examples.py`。
