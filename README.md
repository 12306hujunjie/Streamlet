# Streamlet

[![Tests](https://github.com/12306hujunjie/Streamlet/actions/workflows/test.yml/badge.svg)](https://github.com/12306hujunjie/Streamlet/actions/workflows/test.yml) [![codecov](https://codecov.io/gh/12306hujunjie/Streamlet/branch/main/graph/badge.svg)](https://codecov.io/gh/12306hujunjie/Streamlet) [![PyPI](https://img.shields.io/pypi/v/streamlet-py.svg)](https://pypi.org/project/streamlet-py/) [![Python](https://img.shields.io/pypi/pyversions/streamlet-py.svg)](https://pypi.org/project/streamlet-py/) [![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**通用 Python 并发韧性流水线**——把普通 `def` / `async def` 函数拼成流程，自动接管同步/异步混排、并发限流、超时重试、节点兜底、Pydantic 输入输出校验、运行期状态共享与基于 `run_id` 的实时进度观测。

写数据处理脚本、接口聚合或 AI Agent 流水线时，业务本身往往只有几十行函数，真正把代码写乱的是到处重复的并发限流、重试循环、超时取消、异常降级、跨步传值、入参出参校验与外部进度追踪。Streamlet 仅用 **6 个纯正交控制流节点**（`@node`、`>>`、`parallel`、`each`、`route`、`loop`）搭配 **`Node(fallback=...)` 节点级兜底**、**`ctx.state` 运行期状态**与按需挂载的 **`streamlet.events` 实时进度观测**，让你把普通 Python 函数直接拼成清晰可靠的流水线，本地零服务依赖即可开箱运行。

## 核心特色

- **6 个正交控制流节点，唯一运算符 `>>`**：`@node` 包装普通函数，用 `>>` 串联、`parallel()` 并行、`each()` 批量并发限流、`route(..., key=...)` 透传条件分支、`loop(..., on_exhausted=...)` 有界循环，概念极少、语义直观、无隐式语法糖。
- **节点级统一容错 `fallback`**：通过 `@node(fallback=...)` 或 `node.with_fallback(...)` 声明 0 参或 1 参（接收 `ErrorRecord`）同步/异步兜底函数；兜底内可直接通过 `ctx.node.{name, args, kwargs}` 读取原始入参，重试耗尽、超时、校验失败或业务异常都能平滑降级。
- **实时 `run_id` 进度观测（`streamlet.events`）**：按需传入 `Runtime(events=[MemoryEventBus(), RunTracker(), LoggingEventSink()])`，外部服务可按 `run_id` 实时 SSE 订阅（迟到自动回放转实时）或拉取包含 Flow/Node/Control 完整状态的 `RunSnapshot`；未挂载时热路径零分配。
- **跨步状态 `ctx.state` + 同步/异步混排 + Pydantic 自愈**：`def` 与 `async def` 随意混排，自动按类型注解做入参/出参校验；配合 `RetryPolicy`，当模型返回格式不合法时自动读取 `ctx.node.last_error` 完成自愈重试。
- **保留普通 Python 函数体验 & 6 大 1 对 1 对称扩展包**：被 `@node` 装饰的函数保留完整类型提示，通过 `.fn` 随时独立单测；需要事件流、断点续跑、自定义存储、序列化或 GPU/多进程派发时通过 6 个对称扩展包按需挂载。

## 30 秒快速开始

安装（支持 Python 3.10–3.14）：

```bash
uv add streamlet-py
# 或使用 pip
pip install streamlet-py
```

写下你的第一条流水线——同步函数和异步函数可以直接混排，内置 `@node(retry=..., timeout=...)` 重试超时和 `each(..., concurrency=...)` 并发限流，既能 `.run()` 同步运行，也能用标准库 `asyncio.run(...)` 异步运行：

```python
import asyncio
from streamlet import each, node


@node
def clean(text: str) -> str:
    return text.strip().lower()


@node(retry=2, timeout=5.0)
async def count_words(text: str) -> dict[str, int]:
    await asyncio.sleep(0)
    words = text.split()
    return {"chars": len(text), "words": len(words)}


pipeline = clean >> count_words

# 同步运行单条数据
assert pipeline.run("  Hello Streamlet  ") == {"chars": 15, "words": 2}

# 异步运行 + 批量并发限流（最多同时跑 4 个，自动接管重试与超时）
batch = each(pipeline, concurrency=4)
assert asyncio.run(batch.arun(["  Fast & Clean  ", "  Async Ready  "])) == [
    {"chars": 12, "words": 3},
    {"chars": 11, "words": 2},
]
```

## 日常高频场景速览

### 1. 串联、并行与批量并发限流

用 `parallel(a, b)` 同时跑多个分支：当下游必填参数个数刚好等于并行分支数（或仅接收 `*args`）时，Streamlet 会自动把结果拆开传给下游（需要同时带可选参数请使用 keyword-only：`def merge(a, b, *, opt=1)`）；如需整体接收结果 `tuple`，用单参即可。用 `each(fn, concurrency=...)` 对列表里的每条数据并发处理并控制并发上限（同时受 `Runtime(concurrency=...)` 取最小值保护）：

```python
from streamlet import Runtime, each, node, parallel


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


# 并行执行两个分支，结果自动拆开传给 merge(name, score)
user_flow = parallel(fetch_profile, fetch_score) >> merge
assert user_flow.run(7) == "user-7:70"

# 对列表中的每条数据并发执行，最多同时跑 2 个
batch_flow = batch_ids >> each(user_flow, concurrency=2)
assert batch_flow.run() == [
    "user-1:10",
    "user-2:20",
    "user-3:30",
    "user-4:40",
]

# 也可以配合 Runtime(concurrency=...) 统一控制全局并发上限
assert Runtime(concurrency=2).run(batch_ids >> each(user_flow)) == [
    "user-1:10",
    "user-2:20",
    "user-3:30",
    "user-4:40",
]
```

### 2. 条件分支 `route(..., key=...)` 与透传上游对象

用 `route(branches, *, key=..., default=...)` 通过 `key` 提取路由键，同时把原始上游对象直接透传给命中的分支——无需借助 `ctx.state` 中转，放进 `each(..., concurrency=4)` 并发批量路由零串单，且每个分支节点都能保持纯函数独立单测：

```python
from streamlet import each, node, route


@node
def load_user(user_id: str) -> dict[str, str]:
    return {"id": user_id, "tier": "vip" if user_id.startswith("v") else "std"}


@node
def vip_channel(user: dict[str, str]) -> str:
    return f"priority:{user['id']}"


@node
def std_channel(user: dict[str, str]) -> str:
    return f"normal:{user['id']}"


route_flow = load_user.with_name("load") >> route(
    {"vip": vip_channel},
    key=lambda user: user["tier"],
    default=std_channel,
)
assert route_flow.run("v-01") == "priority:v-01"
assert route_flow.run("u-99") == "normal:u-99"
assert each(route_flow, concurrency=4).run(["v-01", "u-99", "v-02"]) == [
    "priority:v-01",
    "normal:u-99",
    "priority:v-02",
]
```

### 3. 节点级容错 `fallback`、条件重试、超时与批量部分失败

用 `@node(retry=..., timeout=..., fallback=...)` 或 `.with_fallback(...)` / `.with_options(...)` 把重试、超时与降级收口在节点上：
- `RetryPolicy(delay=..., max_delay=..., max_total=..., retry_if=...)` 按状态码精准过滤可重试异常并严格限制总预算；
- `fallback` 支持 0 参默认值或 1 参 `ErrorRecord`（同步或 `async def` 均可），并通过 `current_context().node.{name, args, kwargs}` 读取原始入参；
- 在 `each()` / `parallel()` 批量场景下，`with_fallback(lambda err: err)` 或 `with_fallback(lambda: None)` 即可实现优雅的部分失败隔离：

```python
from streamlet import ErrorRecord, RetryPolicy, current_context, each, node


class ApiError(RuntimeError):
    def __init__(self, status: int) -> None:
        self.status = status
        super().__init__(f"HTTP {status}")


statuses = [429, 200]


@node(
    retry=RetryPolicy(
        max_attempts=3,
        delay=0.0,
        retry_if=lambda e: isinstance(e, ApiError) and e.status in (429, 503),
    ),
    timeout=1.0,
)
def flaky_api(x: int) -> int:
    code = statuses.pop(0)
    if code >= 400:
        raise ApiError(code)
    return x * 2


def recover_parse(err: ErrorRecord) -> str:
    raw = current_context().node.args[0]
    return f"fallback({err.node_name}, raw={raw}):{err.matches(ValueError)}"


@node(fallback=recover_parse)
def parse_positive(x: int) -> int:
    if x < 0:
        raise ValueError(f"negative: {x}")
    return x * 10


assert flaky_api.run(5) == 10
assert parse_positive.run(-3) == "fallback(parse_positive, raw=-3):True"

# 批量场景通过 with_fallback 隔离单条失败（返回 None 或 ErrorRecord）
safe_batch = each(parse_positive.with_fallback(lambda: None))
assert safe_batch.run([2, -1, 4]) == [20, None, 40]
```

### 4. Pydantic 校验与输出自愈重试

直接给节点写上 Pydantic 模型和类型注解，Streamlet 会自动校验并转换输入输出；当模型或外部接口返回格式不合法的数据触发 `OutputValidationError` 时，在 `RetryPolicy` 中声明重试该异常，并在重试时通过 `current_context().node.last_error` 读取上一次校验失败信息完成自愈修正：

```python
from typing import Any

from pydantic import BaseModel

from streamlet import OutputValidationError, RetryPolicy, current_context, node


class Summary(BaseModel):
    title: str
    score: int


@node(
    retry=RetryPolicy(
        max_attempts=3,
        delay=0.0,
        retry_on=(OutputValidationError,),
    )
)
def extract_summary(raw_text: str) -> Summary:
    last_err = current_context().node.last_error
    payload: Any
    if last_err is None:
        # 首次尝试模拟外部模型返回无法转成 int 的脏数据
        payload = {"title": raw_text, "score": "not-a-number"}
    else:
        # 重试时读取上一次 OutputValidationError 反馈并修正输出
        assert "score" in last_err.message
        payload = {"title": raw_text, "score": "95"}
    return payload  # type: ignore[no-any-return]


res = extract_summary.run("Quarterly Report")
assert isinstance(res, Summary) and res.score == 95
```

### 5. 循环迭代与动态子流调用

用 `loop(body, until=..., max_steps=..., on_exhausted="return" | "raise")` 做有上限的循环（`until` 谓词内可安全访问 `current_context()`）；如果下一步子流要在运行期动态决定，在 `async def` 节点内直接 `await subflow.arun(...)` 或 `await subflow.arun_with(args=(...), run_id=current_context().run_id)` 即可。共享 `run_id` 的嵌套子流会自动获得隔离路径前缀（如 `/@dynamic_plan/sub0/@notify`）并标记嵌套生命周期事件，既与父流共享 `ctx.state`，又不会提前截断父流事件流、覆写父流快照或污染断点缓存：

```python
from streamlet import current_context, loop, node


@node
def improve(score: int) -> int:
    return score + 25


# 循环直到分数达到 80（最多 10 轮），或固定运行 3 轮
assert loop(improve, until=lambda s: s >= 80, max_steps=10).run(10) == 85
assert loop(improve, max_steps=3).run(0) == 75


@node
async def notify(channel: str, msg: str) -> str:
    prefix = await current_context().state.get("prefix", "")
    return f"{prefix}sent[{channel}]:{msg}"


@node
async def dynamic_plan(urgent: bool, msg: str) -> str:
    ctx = current_context()
    await ctx.state.set("prefix", "ALERT:")
    channel = "SMS" if urgent else "EMAIL"
    return await notify.arun_with(args=(channel, msg), run_id=ctx.run_id)


assert dynamic_plan.run(True, "done") == "ALERT:sent[SMS]:done"
```

### 6. 按 `run_id` 实时观测进度（`streamlet.events`）与运行时配置

通过 `Runtime(events=[MemoryEventBus(), RunTracker(), LoggingEventSink()])` 按需接入 16 类 Flow/Node/Control 实时事件流与持久化进度视图（任意单个 `EventSink` 抛出业务异常会被框架隔离记告警，绝不影响主流程或其他接收器）：
- **`MemoryEventBus`**：支持 `async with bus.subscribe(run_id, replay=True)` 实时推送（适合 FastAPI SSE / WebSocket，迟到订阅自动回放转实时；慢消费者在缓冲区满时仍保证收到终态事件不挂死；同 `run_id` 重跑自动重置历史桶）；
- **`RunTracker`**：自动绑定 `Runtime.store`（`rt.override(store=...)` 自动重绑），随时通过 `await tracker.get_run(run_id)` 查询包含 Flow/Node/Control 完整进度的 `RunSnapshot`，同 `run_id` 崩溃/改分支重跑自动清理旧轮残留幽灵节点。

```python
import anyio
from streamlet import Runtime, node
from streamlet.events import MemoryEventBus, RunTracker


@node
def fetch(x: int) -> int:
    return x + 1


@node
def scale(x: int) -> int:
    return x * 10


bus = MemoryEventBus()
tracker = RunTracker()
rt = Runtime(concurrency=4, events=[bus, tracker])


async def main() -> None:
    out = await rt.arun_with(fetch >> scale, args=(4,), run_id="job-42")
    assert out == 50

    # 迟到订阅者通过 replay=True 完整回放并遇终态自动退出
    kinds: list[str] = []
    async with bus.subscribe("job-42", replay=True) as stream:
        async for ev in stream:
            kinds.append(ev.kind)
    assert kinds[0] == "flow.started" and kinds[-1] == "flow.succeeded"

    # 随时按 run_id 拉取 Flow + Node + Control 完整快照
    snap = await tracker.get_run("job-42")
    assert snap is not None and snap.status == "succeeded"
    assert snap.nodes["/s0/@fetch"].output == 5
    assert snap.nodes["/s1/@scale"].output == 50


anyio.run(main)
```

需要无侵入替换已有节点做单元测试时，可直接复用 [插件开发指南中的 `MockExecutor` 测试配方](docs/插件开发指南.md#5-实用插件配方业务流单元测试工厂闭包注入与-mockexecutor)。

## 完整示例：订单风控、透传路由与实时进度观测

下面用一个完整示例展示直观的业务编排：接收原始订单字典做 Pydantic 校验 → 并行计算风控分与 VIP 资格 → 用 `route(..., key=...)` 直接透传订单到审批分支（零 `ctx.state` 偷渡、零胶水节点） → 并发履约每个商品并用 `with_fallback(lambda err: err)` 隔离单件缺货错误，同时通过 `RunTracker` 实时观测 `run_id` 执行快照：

```python
import anyio
from pydantic import BaseModel

from streamlet import (
    ErrorRecord,
    Runtime,
    each,
    node,
    parallel,
    route,
)
from streamlet.events import RunTracker


class Order(BaseModel):
    order_id: str
    amount: float
    items: list[str]
    vip: bool = False


class RiskAssessment(BaseModel):
    order: Order
    decision: str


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
def pass_order(order: Order) -> Order:
    return order


@node
def decide(order: Order, score: int, is_vip: bool) -> RiskAssessment:
    decision = "approve" if score < 50 or is_vip else "reject"
    return RiskAssessment(order=order, decision=decision)


@node
def fulfill_item(sku: str) -> str:
    if sku.startswith("OOS"):
        raise LookupError(f"out of stock: {sku}")
    return f"shipped:{sku}"


@node
async def fulfill_order(assessment: RiskAssessment) -> dict[str, object]:
    outcomes = await each(
        fulfill_item.with_fallback(lambda err: err),
        concurrency=4,
    ).arun(assessment.order.items)
    return {
        "order_id": assessment.order.order_id,
        "shipped": [item for item in outcomes if isinstance(item, str)],
        "failed": [
            item.message for item in outcomes if isinstance(item, ErrorRecord)
        ],
    }


@node
def reject_order(assessment: RiskAssessment) -> dict[str, object]:
    return {"order_id": assessment.order.order_id, "status": "manual_review"}


order_pipeline = (
    parse_order
    >> parallel(pass_order, risk_score, check_vip)
    >> decide
    >> route(
        {"approve": fulfill_order},
        key=lambda assessment: assessment.decision,
        default=reject_order,
    )
)


async def main() -> None:
    tracker = RunTracker()
    rt = Runtime(concurrency=4, events=[tracker])
    res_ok = await rt.arun_with(
        order_pipeline,
        args=(
            {
                "order_id": "ORD-1",
                "amount": "1200",
                "items": ["SKU-1", "OOS-2", "SKU-3"],
                "vip": True,
            },
        ),
        run_id="order-run-1",
    )
    assert res_ok == {
        "order_id": "ORD-1",
        "shipped": ["shipped:SKU-1", "shipped:SKU-3"],
        "failed": ["out of stock: OOS-2"],
    }
    snap = await tracker.get_run("order-run-1")
    assert snap is not None and snap.status == "succeeded"
    assert snap.controls["/s3/$route"].detail["key"] == "approve"

    res_rej = await rt.arun(
        order_pipeline,
        {"order_id": "ORD-2", "amount": 1200, "items": ["SKU-1"]},
    )
    assert res_rej == {"order_id": "ORD-2", "status": "manual_review"}


anyio.run(main)
```

## 文档导航

- **[API 参考手册](docs/API参考.md)**：全部 17 个顶层导出与日常接口速查——`@node` / `with_name` / `with_options` / `with_fallback`、6 节点编排（含 `route(..., key=...)` 与 `loop(..., on_exhausted=...)`）、`ctx.state`、`Runtime`、`streamlet.events`、重试/超时/校验与完整异常表。
- **[插件开发指南](docs/插件开发指南.md)**：手把手使用 6 大 1 对 1 扩展包——事件观测（`EventSink` / `MemoryEventBus` / `RunTracker` / `LoggingEventSink`）、行为中间件（`FallbackMiddleware`、`CheckpointMiddleware`）、存储后端（`StateStore`）、序列化器（`Serializer`）、自定义执行器（含 JSON Pull Worker `NodeCall.to_dict/from_dict` 与 `run_node_callable(..., validate=True)`）、整图运行器（`FlowRunner`）与 `MockExecutor` 测试配方。
- **[核心架构设计文档](docs/核心架构设计文档.md)**：43 文件 L0–L9 零环分层架构、8 文件 0 `Protocol` 纯净 `nodes/` 包与 6 个正交节点、6 大对称扩展包、零编译期 `_CallArity` + `_ParallelOutput` 运行时分发、per-leaf `_CallTracker`、原生 `threading.Event` 取消与纯 DIP 装配设计（供维护者与深度定制者查阅）。

## 本地开发与测试

```bash
uv sync --group dev
uv run --frozen pytest --cov=streamlet --cov-branch
uv run --frozen ruff check src/ tests/ && uv run --frozen mypy src/streamlet/ tests/typecheck/
```

## 许可证

MIT — 详见 [LICENSE](LICENSE)。
