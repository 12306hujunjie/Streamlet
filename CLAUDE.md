# CLAUDE.md

Streamlet v2 开发与架构指南。公共接口与用户契约以 [docs/API参考.md](docs/API参考.md) 为唯一事实源。

## PDM 命令与质量门禁

```bash
pdm lock --check && pdm install -G dev              # 校验锁文件并安装依赖
pdm run pytest                                    # 运行测试（含 docs python 示例验证）
pdm run pytest --cov=src/streamlet --cov-report=term-missing
pdm run ruff check src/ tests/ && pdm run ruff format --check src/ tests/
pdm run mypy src/streamlet/ tests/typecheck/
pdm run bandit -r src/
pdm build                                         # 验证打包（提交前清理 dist/）
```

## v2 源码架构与模块依赖

| 模块 | 职责 |
|------|------|
| `__init__.py` | 纯重导出层，维护 30 个 `__all__` 公开符号 |
| `flow.py` | 薄 DSL 入口：`@node`、`Node[P, R]`、`Flow[OutT]`、`loop`、算符与签名暴露 |
| `engine.py` | 调度核心：`Engine`（多标签 `tags` 能力路由）、`LocalRunner`、`InMemoryArtifactStore`、`_RunScope` |
| `wiring.py` | 构建期装配编译器：`compile_wiring`、五级参数解析、SSA 分支汇合、`WiringPlan` |
| `plugins.py` | 可插拔协议层：`Runner`、`ArtifactStore`、`FlowPlugin`、`Artifact` 信封、`TaskStatus`/`TaskEvent` |
| `ir.py` | 纯声明 IR：`GraphSpec`、`NodeSpec`、`PortSpec`、`Result[T]`、`normalize_tags`、`is_domain_type` |
| `retry.py` | 不可变 `RetryConfig`、退避计算与 `retryable` 重试判定 |
| `exceptions.py` | 8 个框架异常继承层次（`StreamletException` 基类与 `retryable` 协议） |
| `py.typed` | PEP 561 类型声明标记 |

```mermaid
flowchart TD
    init["__init__.py"] --> flow["flow.py"]
    init --> engine["engine.py"]
    init --> plugins["plugins.py"]
    init --> ir["ir.py"]
    init --> retry["retry.py"]
    init --> exceptions["exceptions.py"]
    flow --> engine
    flow --> wiring["wiring.py"]
    flow --> ir
    flow --> retry
    flow --> exceptions
    engine --> plugins
    engine --> wiring
    engine --> ir
    engine --> exceptions
    plugins --> ir
    wiring --> ir
    wiring --> exceptions
    ir --> retry
    ir --> exceptions
```

## 严格分层边界

1. **Declaration IR（`ir.py`, `retry.py`, `exceptions.py`）**：纯数据结构与类型检查，绝不引入执行调度或事件循环逻辑。
2. **Wiring Compiler（`wiring.py`）**：仅负责构建期静态拓扑推导、SSA 汇合与签名提升，零运行时副作用。
3. **Pluggable Execution Engine & DSL（`plugins.py`, `engine.py`, `flow.py`）**：`plugins.py` 定义稳定协议；`engine.py` 编排调度与重试/超时隔离；`flow.py` 只做薄 DSL 拼装与入口适配。

## 关键不变式与隐蔽约束

- **Python 3.10–3.14 异步超时**：`>=3.11` 用 `asyncio.timeout` + `cm.expired()`，3.10 回退 `create_task` + `call_later`；仅预算耗尽抛 `NodeTimeoutException`，用户函数内部抛出的 `TimeoutError` 原样透传。
- **同步超时与协同取消**：使用 `threading.Thread(daemon=True)` + `contextvars.copy_context().run` + `threading.Event`（禁止引入第三方线程超时库或 `ThreadPoolExecutor`）；工作线程对 `ContextVar` 的修改不回写主线程，超时时通过协同 `cancel_event` 立即阻断后台后续重试。
- **Engine 统一契约与多标签调度**：`Engine._invoke_runner_with_policies`（覆盖任务节点、子流工厂及 `until`/`when` 节点谓词）对所有 `Runner` 统一执行输入校验、递增 `ExecutionContext.attempt` 与 `RETRYING` 事件的重试循环、总 `timeout` 预算及 `ValueArtifact` 输出校验（`RefArtifact`/`StreamArtifact` 保持零拷贝跳过急切校验），并在 `on_flow_end(..., error: BaseException | None)` 中保证取消路径也触发收尾；`normalize_tags` 先检查 `str` 再检查 `Iterable`，`Engine._select_runner` 按 `node.tags <= worker_tags` 匹配并以 `(len(worker_tags) - len(spec.tags), reg_index)` 择优。
- **Carrier vs Domain 与 `Result[T]` 校验**：`is_domain_type` 识别结构化领域类型及其包装，`str`/`int`/`dict` 等 Carrier 跨步复用须同名或 `.bind()`；`is_type_compatible` 拒绝 `bool` 匹配 `int`；含 `Result[T]` 的类型适配器须启用 `revalidate_instances="always"` 以校验内部 `T`；提升参数只要任一消费者无默认值即保持必填。
- **同步返回 awaitable 拒绝**：`_reject_sync_awaitable` 在重试循环之外关闭泄漏协程并直接抛 `TypeError`，绝不触发重试。
- **预留缝（Cyclic & Streaming）**：`GraphSpec.with_back_edge` + `BackEdgeTransition` 受 `max_jumps` 与 `Engine.max_steps` 约束（越界抛 `MaxStepsExceededException`）；`StreamArtifact` 与 `sync_stream`/`async_stream` 在 `LocalRunner` 中显式抛 `NotImplementedError`，由自定义 `Runner` 承接。
- **自包含 IR 与组合不变式**：`GraphSpec` 完全自包含（无 `Flow._bound_kwargs`），`Flow.bind()` 经 `_bake_flow_binds` 结构化烘焙至 `Task`/`Subflow`、`LoopVertex.initial_kwargs`（`loop_initial_names` 覆盖整棵循环体，结转后 `finally:` 恢复 `hoisted_artifacts`）与 `MapVertex.has_bound_sequence`；`LoopVertex` 为一等顶点支持 `LoopVertex.try_()` 独立作用域及后接 `RouteTransition`（单源 `branch_vertex_ids`/`default_vertex_ids`），多顶点 `Flow.try_()` 封装为 `SubflowVertex`；组合传播 `.with_engine()`（冲突抛 `WiringError`），`Flow.map()` 经 `MapVertex.body_graph` 复用当前 `Engine`，`@node` 安全解析局部注解，`Node`/`Flow` 均禁止 pickle。

## 编码与测试规范

- Python `>=3.10`，全量函数严格通过 `mypy` strict 与 `ruff`（行宽 88、双引号、空格缩进）；唯一运行时依赖为 `pydantic`。
- 异常必须继承 `StreamletException`（业务可重试异常继承 `UserBusinessException`）；新增公开符号必须同步更新 `__init__.py::__all__` 与 `docs/API参考.md`。
- 测试基于 `@node` 与真实 `Engine`/`Runner`/`ArtifactStore`/`FlowPlugin` 实现，不做核心装配 mocking。
- 修改 `README.md` 或 `docs/API参考.md` 的 `python` 代码块后必须运行 `pdm run pytest tests/test_docs_examples.py`（签名块用 ```` ```signature ````）。
