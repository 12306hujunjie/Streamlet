# Streamlet

[![Tests](https://github.com/12306hujunjie/Streamlet/actions/workflows/test.yml/badge.svg)](https://github.com/12306hujunjie/Streamlet/actions/workflows/test.yml) [![codecov](https://codecov.io/gh/12306hujunjie/Streamlet/branch/main/graph/badge.svg)](https://codecov.io/gh/12306hujunjie/Streamlet) [![PyPI](https://img.shields.io/pypi/v/streamlet-py.svg)](https://pypi.org/project/streamlet-py/) [![Python](https://img.shields.io/pypi/pyversions/streamlet-py.svg)](https://pypi.org/project/streamlet-py/) [![License](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/12306hujunjie/Streamlet/blob/main/LICENSE)

**用自然 Python 表达式编排工作流，本地脚本开箱即跑，按需平滑扩展到并发集群。**

在 Python 里写多步数据处理、自动化脚本或 AI Agent 流水线时，手写胶水代码很快就会被并发控制、超时重试、异常兜底和参数校验淹没；而直接引入 Airflow、Temporal 这类重型调度平台，开发和部署成本又太高。Streamlet 让你直接用 `@node` 和 `>>`、`[...]`、`{...}`、`|` 把普通函数拼成清晰可读的工作流——零服务依赖即可在本地运行，随着业务增长，同一份流程定义还能通过插件无缝接入多进程、GPU Worker 或外部编排系统。

## 核心特色

- **表达式即工作流**：用 `>>` 串联、`par()` / `[a, b]` 并行、`each()` / `[fn, ...]` 批量并发、`route()` / `{k: b}` 条件路由、`|` 异常兜底、`loop` 循环与 `named` 引用上游中间结果，流程结构一眼看清。
- **同步与异步无缝混排**：`def` 与 `async def` 节点随意混用，内置并发限流、单次超时、整流超时与指数退避重试，不再手写 `asyncio.Semaphore` 和重试循环。
- **开箱即用的 Pydantic 校验与输出自愈**：直接根据函数的类型注解自动转换和校验入参/出参；配合 `RetryPolicy`，当大模型返回格式不对时自动触发自愈重试。
- **保持普通 Python 函数体验**：被 `@node` 装饰的函数保留完整类型提示，通过 `.fn` 随时独立单测；任意流程调用 `flow.to_mermaid()` 一行导出 Mermaid 流程图。
- **同一份流定义，平滑插拔扩展**：本地默认直接跑；需要时无需改业务流程，通过插件即可切换多进程/GPU 执行器、接入链路追踪、缓存断点，或自定义人工审批等扩展语法。

## 30 秒快速开始

安装（支持 Python 3.10–3.14）：

```bash
uv add streamlet-py
# 或使用 pip
pip install streamlet-py
```

写下你的第一个工作流——同步函数和异步函数可以直接混排，既能用 `.run()` 同步执行，也能在异步环境中用 `await .arun()` 执行：

```python
import asyncio
from streamlet import node


@node
def clean(text: str) -> str:
    return text.strip().lower()


@node
async def count_words(text: str) -> dict[str, int]:
    await asyncio.sleep(0)
    words = text.split()
    return {"chars": len(text), "words": len(words)}


pipeline = clean >> count_words

# 同步运行
assert pipeline.run("  Hello Streamlet  ") == {"chars": 15, "words": 2}

# 异步运行
assert asyncio.run(pipeline.arun("  Fast & Clean  ")) == {"chars": 12, "words": 3}
```

## 常用功能直观速览

### 1. 串联、并行扇出与批量并发限流

用 `par(a, b)` / `[a, b]` 同时跑多个分支（结果按精确必填元数自动解包传给多参下游），用 `each(item_fn, concurrency=...)`（或简写 `[item_fn, ...]`）对列表元素并发批处理，并可按单步 `concurrency` 或 `Runtime(concurrency=...)` 控制最大并发数。强类型或需要独立配置（如步骤级 `concurrency`、入口绑参、独立运行）时优先使用 `par` / `each` / `route`；简单内联管道可使用 `[...]` / `>> {...}` 简写，且路由字典 `{...}` 仅支持放在 `>>` 右侧：

```python
from streamlet import Runtime, each, node


@node
def fetch_profile(uid: int) -> str:
    return f"user-{uid}"


@node
def fetch_score(uid: int) -> int:
    return uid * 10


@node
def merge(name: str, score: int) -> str:
    return f"{name}:{score}"


@node
def batch_ids() -> list[int]:
    return [1, 2, 3, 4]


# 静态并行：fetch_profile 和 fetch_score 并发执行，结果自动解包传给 merge
user_flow = [fetch_profile, fetch_score] >> merge
assert user_flow.run(7) == "user-7:70"

# 批量并发：一等组合子 each() 支持步骤级 concurrency 限流与独立运行
batch_flow = batch_ids >> each(user_flow, concurrency=2)
assert batch_flow.run() == [
    "user-1:10",
    "user-2:20",
    "user-3:30",
    "user-4:40",
]

# 亦保留 [step, ...] 简写配合 Runtime(concurrency=...) 统一限流
assert Runtime(concurrency=2).run(batch_ids >> [user_flow, ...]) == [
    "user-1:10",
    "user-2:20",
    "user-3:30",
    "user-4:40",
]
```

### 2. 条件路由与上游中间结果引用

用 `route({key: branch}, default=...)`（或简写 `{key: branch, ...: default}`）根据上游返回值做分支路由；需要跨步骤复用较早节点的输出时，用 `named()` 命名并通过 `.out` 显式绑定：

```python
from streamlet import named, node, route


@node
def load_user(user_id: str) -> dict[str, str]:
    return {"id": user_id, "tier": "vip" if user_id.startswith("v") else "std"}


@node
def classify(user: dict[str, str]) -> str:
    return user["tier"]


@node
def vip_channel(user: dict[str, str]) -> str:
    return f"priority:{user['id']}"


@node
def std_channel(user: dict[str, str]) -> str:
    return f"normal:{user['id']}"


loaded = named("user", load_user)
route_flow = (
    loaded
    >> classify
    >> route(
        {"vip": vip_channel(user=loaded.out)},
        default=std_channel(user=loaded.out),
    )
)
assert route_flow.run("v-01") == "priority:v-01"
assert route_flow.run("u-99") == "normal:u-99"
```

### 3. 容错兜底、安全包装 `safe()`、重试与超时

用 `@node(retry=..., timeout=...)` 声明重试和单次超时；用 `|` 指定异常兜底（支持按异常类型分派并通过 `Error` 拿到错误详情）；批处理中用 `safe()` 隔离单条失败，避免一处报错拖垮整批任务：

```python
from streamlet import Error, ErrorRecord, Result, RetryPolicy, node, safe

attempts = 0


@node(
    retry=RetryPolicy(max_attempts=3, backoff_s=0.0),
    timeout=1.0,
)
def flaky_api(x: int) -> int:
    global attempts
    attempts += 1
    if attempts < 2:
        raise ConnectionError("temporary network blip")
    return x * 2


@node
def parse_positive(x: int) -> int:
    if x < 0:
        raise ValueError(f"negative: {x}")
    return x * 10


@node
def fallback(x: int, err: ErrorRecord) -> str:
    return f"fallback({x}):{err.matches(ValueError)}"


assert flaky_api.run(5) == 10
assert (parse_positive | {ValueError: fallback(err=Error)}).run(-3) == "fallback(-3):True"

# safe() 将成功/失败都封装为 Result，不会中断整个批处理
results: list[Result[int]] = [
    safe(parse_positive).run(-1),
    safe(parse_positive).run(4),
]
assert not results[0].ok and results[1].unwrap() == 40
```

### 4. 循环迭代与动态子流

用 `loop(step, until=..., max_steps=...)` 或 `step * n` 做有界循环；如果流程下一步需要在运行时动态决定（例如 AI Agent 现场规划任务），节点直接返回一个新的 `Flow` 即可自动衔接执行：

```python
from streamlet import Flow, loop, node


@node
def improve(score: int) -> int:
    return score + 25


# 循环直到满足条件（最多 10 轮）
assert loop(improve, until=lambda s: s >= 80, max_steps=10).run(10) == 85
assert (improve * 3).run(0) == 75


@node
def notify(msg: str) -> str:
    return f"sent:{msg}"


@node
def dynamic_plan(urgent: bool) -> Flow[str]:
    # 运行时动态决定返回的后续子流
    tag = "SMS" if urgent else "EMAIL"
    return notify(msg=f"[{tag}] done")


assert dynamic_plan.run(True) == "sent:[SMS] done"
```

### 5. Pydantic 自动校验与 LLM 输出自愈重试

直接给节点写 Pydantic 模型和类型注解，Streamlet 会自动把 `dict` / 字符串安全转换成目标类型；当模型输出格式不合格触发 `OutputValidationError` 时，配上 `RetryPolicy` 即可自动重试自愈：

```python
from pydantic import BaseModel

from streamlet import OutputValidationError, RetryPolicy, node


class Summary(BaseModel):
    title: str
    score: int


calls = 0


@node(
    retry=RetryPolicy(
        max_attempts=3,
        backoff_s=0.0,
        retry_on=(OutputValidationError,),
    )
)
def extract_summary(raw_text: str) -> Summary:
    global calls
    calls += 1
    if calls == 1:
        # 模拟第一次 LLM 返回了无法转成 int 的脏数据
        return {"title": raw_text, "score": "not-a-number"}  # type: ignore[return-value]
    return {"title": raw_text, "score": "95"}  # type: ignore[return-value]


res = extract_summary.run("Quarterly Report")
assert isinstance(res, Summary) and res.score == 95
assert calls == 2
```

### 6. 一行生成 Mermaid 流程图

任何编排好的流程都可以直接导出为标准 Mermaid 流程图，贴到 Markdown、文档站或 PR 描述里就能渲染：

```python
from streamlet import node


@node
def load(x: int) -> int:
    return x


@node
def check_a(x: int) -> int:
    return x + 1


@node
def check_b(x: int) -> int:
    return x * 2


@node
def finish(a: int, b: int) -> int:
    return a + b


diagram = (load >> [check_a, check_b] >> finish).to_mermaid()
assert diagram.startswith("flowchart LR")
assert "check_a" in diagram and "check_b" in diagram
```

## 完整场景示例：订单风控与批量履约流水线

下面用一个完整示例串起真实业务场景：接收原始订单字典自动做 Pydantic 校验 -> 并行计算风控分和 VIP 资格 -> 按规则分流审批 -> 并发履约每个商品并容错汇总：

```python
from pydantic import BaseModel

from streamlet import Result, Runtime, named, node, safe


class Order(BaseModel):
    order_id: str
    amount: float
    items: list[str]
    vip: bool = False


@node
def parse_order(order: Order) -> Order:
    return order


@node
def risk_score(order: Order) -> int:
    return 15 if order.amount < 500 else 85


@node
def check_vip(order: Order) -> bool:
    return order.vip


@node
def decide(score: int, is_vip: bool, order: Order) -> str:
    return "approve" if score < 50 or is_vip else "reject"


@node
def extract_items(order: Order) -> list[str]:
    return order.items


@node
def fulfill_item(sku: str) -> str:
    if sku.startswith("OOS"):
        raise LookupError(f"out of stock: {sku}")
    return f"shipped:{sku}"


@node
def build_receipt(results: list[Result[str]], order: Order) -> dict[str, object]:
    return {
        "order_id": order.order_id,
        "shipped": [r.unwrap() for r in results if r.ok],
        "failed": [r.error.message for r in results if not r.ok and r.error],
    }


@node
def reject_order(order: Order) -> dict[str, object]:
    return {"order_id": order.order_id, "status": "manual_review"}


parsed = named("order", parse_order)
order_pipeline = (
    parsed
    >> [risk_score, check_vip]
    >> decide(order=parsed.out)
    >> {
        "approve": (
            extract_items(order=parsed.out)
            >> [safe(fulfill_item), ...]
            >> build_receipt(order=parsed.out)
        ),
        ...: reject_order(order=parsed.out),
    }
)

rt = Runtime(concurrency=4)
assert rt.run(
    order_pipeline,
    {"order_id": "ORD-1", "amount": "1200", "items": ["SKU-1", "OOS-2", "SKU-3"], "vip": True},
) == {
    "order_id": "ORD-1",
    "shipped": ["shipped:SKU-1", "shipped:SKU-3"],
    "failed": ["out of stock: OOS-2"],
}
assert rt.run(
    order_pipeline,
    {"order_id": "ORD-2", "amount": 1200, "items": ["SKU-1"]},
) == {"order_id": "ORD-2", "status": "manual_review"}
```

## 文档导航

- **[API 参考手册](https://github.com/12306hujunjie/Streamlet/blob/main/docs/API%E5%8F%82%E8%80%83.md)**：全部功能与参数速查——`@node`、全套流程编排语法、`Runtime` 与运行期上下文、重试/超时/校验、完整异常表。
- **[插件开发指南](https://github.com/12306hujunjie/Streamlet/blob/main/docs/%E6%8F%92%E4%BB%B6%E5%BC%80%E5%8F%91%E6%8C%87%E5%8D%97.md)**：手把手编写中间件（追踪/缓存）、自定义执行器（多进程/GPU 标签路由）、自定义整图运行器、导出器与人工审批等扩展语法。
- **[核心架构设计文档](https://github.com/12306hujunjie/Streamlet/blob/main/docs/%E6%A0%B8%E5%BF%83%E6%9E%B6%E6%9E%84%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3.md)**：底层 IR、静态编译原理与微内核设计契约（供框架贡献者与深度定制者查阅）。

## 本地开发与测试

```bash
uv sync --group dev
uv run --frozen pytest --cov=streamlet --cov-branch
uv run --frozen ruff check src/ tests/ && uv run --frozen mypy src/streamlet/ tests/typecheck/
```

## 许可证

MIT — 详见 [LICENSE](https://github.com/12306hujunjie/Streamlet/blob/main/LICENSE)。
