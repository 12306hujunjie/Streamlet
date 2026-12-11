# Streamlet

[![Tests](https://github.com/12306hujunjie/Streamlet/actions/workflows/test.yml/badge.svg)](https://github.com/12306hujunjie/Streamlet/actions/workflows/test.yml) [![codecov](https://codecov.io/gh/12306hujunjie/Streamlet/branch/main/graph/badge.svg)](https://codecov.io/gh/12306hujunjie/Streamlet) [![PyPI](https://img.shields.io/pypi/v/streamlet-py.svg)](https://pypi.org/project/streamlet-py/) [![Python](https://img.shields.io/pypi/pyversions/streamlet-py.svg)](https://pypi.org/project/streamlet-py/) [![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**类型驱动的声明式 DAG 工作流框架**：以最小暴露口 `@node` 与顶层算符组合业务流，构建期完成 `typing` 自动装配，运行时由可插拔调度底座驱动执行。

- **最小暴露口 `@node`**：函数、协程或子流工厂一键转为节点，内置 Pydantic 校验、重试与超时控制。
- **构建期 `typing` 自动装配**：`Domain` 类型跨层按类型解析，`Carrier` 基础类型就近管道传递或按生产者名匹配，冲突在构建期以 `WiringError` 暴露。
- **顶层符号 DAG**：`>>`、`[...]`、`{...: ...}`、`* n`、`loop`、`.map()`、`.try_()`、`.bind()` 声明顺序、并行、分支、循环与容错。
- **可插拔能力调度底座**：`Engine` 解耦多标签 `Runner`（子集且最特化匹配 `node.tags <= worker_tags`）、`ArtifactStore` 与 `FlowPlugin`。
- **唯一运行时依赖 `pydantic`**：纯标准库实现并发调度、超时控制与上下文隔离，无额外第三方依赖。

## 快速开始

```bash
pip install streamlet-py
```

```python
from streamlet import node

@node
def double(x: int) -> int: return x * 2
@node
def add_ten(x: int) -> int: return x + 10

assert (double >> add_ten)(5) == 20
```

## 算符与动态装配

| 语法 | 语义 | 说明 |
|------|------|------|
| `a >> b` | 顺序连接 | 兼容单参管道自动传递，其余参数按作用域或签名提升解析 |
| `[a, b]` | 并行扇出 | 独立作用域并发执行，故障快速取消 sibling；同构输出聚为 `list[T]` |
| `a >> {k: b, ...: d}` | 条件路由 | 按 `a` 返回值匹配分支，`...` 为默认分支；汇合执行 SSA 类型交集检查 |
| `step * n` / `loop(step, max_steps=n, until=pred)` | 有界循环 | 最多执行 `n` 轮，支持 `until` 终止谓词与兼容输出自动结转 |
| `step.map(over=...)` | 动态扇出 | 按上游 `Sequence` 元素并发展开，其余参数广播至每个子任务 |
| `step.try_()` | 局域容错 | 捕获业务异常为 `Result[T]` 值沿下游流转 |
| `step.bind(**kwargs)` | 不可变预绑定 | 预绑定节点或提升后的流参数，未知参数名在构建期报 `WiringError` |

> 完整签名、装配契约、插件协议与异常体系见 **[API 参考](docs/API参考.md)**（唯一事实源）。

## 示例

### 1. 跨层类型推导 + 并行 + 条件分支 + `to_mermaid()`

```python
from pydantic import BaseModel
from streamlet import node

class Order(BaseModel):
    id: str
    amount: float

class RiskReport(BaseModel):
    score: int
    route: str

@node
def parse_order(raw: dict) -> Order: return Order(**raw)
@node
def score_risk(order: Order) -> RiskReport:
    return RiskReport(score=10, route="fast" if order.amount < 500 else "manual")
@node
def is_vip(order: Order) -> bool: return order.id.startswith("vip-")
@node
def pick_route(report: RiskReport) -> str: return report.route
@node
def fast_approve(order: Order, report: RiskReport) -> str: return f"{order.id}:approved({report.score})"
@node
def manual_review(order: Order, is_vip: bool) -> str: return f"{order.id}:review(vip={is_vip})"

workflow = parse_order >> [score_risk, is_vip] >> pick_route >> {"fast": fast_approve, ...: manual_review}
assert "flowchart TD" in workflow.to_mermaid()
assert workflow({"id": "vip-1", "amount": 120.0}) == "vip-1:approved(10)"
assert workflow({"id": "std-2", "amount": 900.0}) == "std-2:review(vip=False)"
```

### 2. `.map()` 动态扇出与 `.try_()` 局域容错

```python
from streamlet import Result, node

@node
def parse_ids(raw: str) -> list[int]: return [int(x) for x in raw.split(",")]
@node
def scale(item: int, factor: int = 2) -> int:
    if item < 0: raise ValueError(f"negative: {item}")
    return item * factor
@node
def collect(results: list[Result[int]]) -> dict[str, list[int]]:
    return {"ok": [r.unwrap() for r in results if r.ok], "failed_idx": [i for i, r in enumerate(results) if not r.ok]}

flow = parse_ids >> scale.try_().map(over="item") >> collect
assert flow("3,-1,5", factor=10) == {"ok": [30, 50], "failed_idx": [1]}
```

### 3. 多标签能力调度 `Runner` 与 `FlowPlugin` 插件扩展

```python
from typing import Any
from streamlet import Artifact, Engine, ExecutionContext, FlowPlugin, GraphSpec, NodeSpec, Runner, TaskEvent, ValueArtifact, node

class WorkerRunner:
    def __init__(self, label: str, tags: set[str]) -> None:
        self.label, self.tags = label, frozenset(tags)
    async def execute(self, spec: NodeSpec, args: tuple[Any, ...], kwargs: dict[str, Any], context: ExecutionContext) -> Artifact[Any]:
        return ValueArtifact(value=f"[{self.label}#{context.attempt}] {spec.fn(*args, **kwargs)}")

class AuditPlugin:
    def __init__(self) -> None:
        self.events: list[tuple[str, frozenset[str]]] = []
        self.finished = False
    def on_flow_start(self, graph: GraphSpec, run_id: str) -> None: del graph, run_id
    def on_task_event(self, event: TaskEvent) -> None:
        if event.status.value == "COMPLETED": self.events.append((event.node_name, event.tags))
    def on_flow_end(self, graph: GraphSpec, run_id: str, error: BaseException | None = None) -> None: self.finished = True

@node
def clean(text: str) -> str: return text.strip().upper()
@node(tags={"gpu", "cuda12"})
def embed(text: str) -> str: return f"vec({text})"

broad, exact, plugin = WorkerRunner("cluster", {"gpu", "cuda12", "h100"}), WorkerRunner("cuda", {"gpu", "cuda12"}), AuditPlugin()
assert isinstance(exact, Runner) and isinstance(plugin, FlowPlugin)
flow = (clean >> embed).with_engine(Engine(runners=[broad, exact], plugins=[plugin], strict_tags=True))
assert flow("  hi ") == "[cuda#1] vec(HI)"
assert plugin.finished and ("embed", frozenset({"gpu", "cuda12"})) in plugin.events
```

## 开发命令

```bash
pdm install -G dev && pdm run pytest             # 安装依赖并运行测试
pdm run pytest --cov=src/streamlet                # 覆盖率报告
pdm run ruff check src/ tests/ && pdm run ruff format --check src/ tests/
pdm run mypy src/streamlet/ tests/typecheck/ && pdm run bandit -r src/
```

## 许可证

MIT — 详见 [LICENSE](LICENSE)。
