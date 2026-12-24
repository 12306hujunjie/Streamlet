# Streamlet

[![Tests](https://github.com/12306hujunjie/Streamlet/actions/workflows/test.yml/badge.svg)](https://github.com/12306hujunjie/Streamlet/actions/workflows/test.yml) [![codecov](https://codecov.io/gh/12306hujunjie/Streamlet/branch/main/graph/badge.svg)](https://codecov.io/gh/12306hujunjie/Streamlet) [![PyPI](https://img.shields.io/pypi/v/streamlet-py.svg)](https://pypi.org/project/streamlet-py/) [![Python](https://img.shields.io/pypi/pyversions/streamlet-py.svg)](https://pypi.org/project/streamlet-py/) [![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**零方法链、可插拔微内核的声明式 DAG 工作流框架**：使用普通类型注解 Python 函数与 `@node` 定义任务，通过简洁的顶层符号与 `Depends` 组合 DAG，由 Flask 式微内核 `Engine` 驱动执行。

- **极简导出面**：顶层 `streamlet` 仅 **15** 个导出，扩展 SPI `streamlet.plugins` 仅 **21** 个导出。
- **Flask 式微内核与 4 个标准槽位**：`ArtifactStore`（单次写入 SSA 唯一键）、`Worker`（多标签能力路由）、`TaskMiddleware`（默认洋葱链：`ValidationMiddleware -> TimeoutMiddleware -> RetryMiddleware`）与 `Observer`（异常隔离生命周期钩子），通过 `StreamletPlugin.init_engine(engine)` 与 `engine.extensions` 注册。
- **清晰的三方职责边界**：静态类型交给 `mypy`/`pyright`；运行期校验与类型转换（如 `dict -> BaseModel`）交给 Pydantic `ValidationMiddleware`；核心 `wiring.py` 仅负责结构化 DAG、参数元数与 `Depends` 装配。
- **成熟依赖**：仅依赖 `pydantic>=2.11.7` 与 `tenacity>=9.0.0`，支持 Python `3.10`–`3.14`，且**零隐式 `deepcopy`**。

## 快速开始

```bash
pip install streamlet-py
```

```python
from streamlet import node

@node
def double(x: int) -> int:
    return x * 2

@node
def add_ten(x: int) -> int:
    return x + 10

assert (double >> add_ten).run(5) == 20
```

## 常用语法速览

| 语法 | 作用 |
|------|------|
| `step(k=v)` | 唯一声明式参数绑定入口（覆盖 `Depends`；执行请用 `.run()` / `await .arun()`） |
| `Annotated[T, Depends(up)]` | 显式引用上游 `@node` 缓存产出（支持条件分支默认值与二阶段外层解析） |
| `a >> b` / `[a, b]` | 顺序管道与静态并行（终端 `[a, b]` 返回 `tuple`，下游按解包或容器形态聚合） |
| `[step, ...]` | 动态序列映射（并发扇出，拒绝 `str`/`bytes`/`Mapping`） |
| `a >> {k: b, ...: d}` | 条件路由（支持 `None` 键，未选中分支发出 `SKIPPED`） |
| `primary \| fallback` | 异常回退（支持 typed `err` 与 `RetryExhaustedError.last_exception` 匹配） |
| `safe(step)` | 故障隔离，返回 `Flow[Result[OutT]]` |
| `step * n` / `loop(step, until=..., max_steps=...)` | 有界 do-while 循环 |

> 完整签名、字段表、边界规则与异常体系见 **[docs/API参考.md](docs/API参考.md)**（唯一事实源）。

## 示例

### 1. Pydantic 自动转换、`Depends`、并行、路由与 `to_mermaid()`

```python
from typing import Annotated
from pydantic import BaseModel
from streamlet import Depends, node

class Order(BaseModel):
    id: str
    amount: float

@node
def parse_order(raw: Order) -> Order:
    return raw

@node
def risk_score(order: Order) -> int:
    return 10 if order.amount < 500 else 80

@node
def is_vip(order: Order) -> bool:
    return order.id.startswith("vip-")

@node
def pick_route(score: int, vip: bool) -> str:
    return "fast" if score < 50 or vip else "manual"

@node
def fast_approve(order: Annotated[Order, Depends(parse_order)]) -> str:
    return f"{order.id}:approved"

@node
def manual_review(order: Annotated[Order, Depends(parse_order)]) -> str:
    return f"{order.id}:review"

workflow = (
    parse_order
    >> [risk_score, is_vip]
    >> pick_route
    >> {"fast": fast_approve, ...: manual_review}
)
assert "flowchart TD" in workflow.to_mermaid()
assert workflow.run({"id": "vip-1", "amount": 900.0}) == "vip-1:approved"
assert workflow.run({"id": "std-2", "amount": 900.0}) == "std-2:review"
```

### 2. 动态映射、`safe()` 与异常回退

```python
from streamlet import Result, node, safe

@node
def parse_ids(raw: str) -> list[int]:
    return [int(x) for x in raw.split(",")]

@node
def scale(item: int, factor: int = 2) -> int:
    if item < 0:
        raise ValueError(f"negative: {item}")
    return item * factor

@node
def summarize(results: list[Result[int]]) -> dict[str, list[int]]:
    return {
        "ok": [r.unwrap() for r in results if r.ok],
        "failed_idx": [i for i, r in enumerate(results) if not r.ok],
    }

@node
def primary(prompt: str, model: str = "gpt-4o") -> str:
    raise RuntimeError(f"unavailable: {model}")

@node
def backup(prompt: str, model: str = "llama3") -> str:
    return f"{model}:{prompt}"

assert (parse_ids >> [safe(scale(factor=10)), ...] >> summarize).run("3,-1,5") == {
    "ok": [30, 50],
    "failed_idx": [1],
}
assert (primary(model="gpt-4o") | backup).run("hello") == "llama3:hello"
```

### 3. 微内核插件 `StreamletPlugin`、标签路由 `Worker` 与 `Observer`

```python
from typing import Any
from streamlet import Engine, node
from streamlet.plugins import Observer, TaskContext, TaskEvent, TaskSpec, TaskStatus

class TagWorker:
    def __init__(self, label: str, tags: set[str]) -> None:
        self.label = label
        self._tags = frozenset(tags)

    @property
    def tags(self) -> frozenset[str]:
        return self._tags

    async def execute(
        self,
        task: TaskSpec,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        ctx: TaskContext,
    ) -> Any:
        del ctx
        return f"[{self.label}] {task.fn(*args, **kwargs)}"

class AuditPlugin:
    def init_engine(self, engine: Engine) -> None:
        log: list[tuple[str, frozenset[str]]] = []
        engine.extensions["audit"] = log

        class _AuditObserver(Observer):
            def on_task_event(self, event: TaskEvent) -> None:
                if event.status == TaskStatus.COMPLETED:
                    log.append((event.node_name, event.tags))

        engine.add_observer(_AuditObserver())

@node
def clean(text: str) -> str:
    return text.strip().upper()

@node(tags={"gpu", "cuda12"})
def embed(text: str) -> str:
    return f"vec({text})"

engine = Engine(
    workers=[TagWorker("cluster", {"gpu", "cuda12", "h100"}), TagWorker("cuda", {"gpu", "cuda12"})],
    plugins=[AuditPlugin()],
    strict_tags=True,
)
assert engine.run(clean >> embed, "  hi ") == "[cuda] vec(HI)"
assert ("embed", frozenset({"gpu", "cuda12"})) in engine.extensions["audit"]
```

## 文档索引

- **[API 参考（SSOT）](docs/API参考.md)**：15 + 21 全部导出、微内核槽位与洋葱顺序、三规则装配与边界契约、异常体系。
- **[开发与架构指南](CLAUDE.md)**：模块 DAG、编码准则、验证命令与贡献约束。

## 开发命令

```bash
pdm install -G dev && pdm run pytest
pdm run pytest --cov=src/streamlet --cov-report=term-missing
pdm run ruff check src/ tests/ && pdm run ruff format --check src/ tests/
pdm run mypy src/streamlet/ tests/typecheck/ && pdm run bandit -r src/
```

## 许可证

MIT — 详见 [LICENSE](LICENSE)。
