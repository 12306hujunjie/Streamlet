# Streamlet

[![Tests](https://github.com/12306hujunjie/Streamlet/actions/workflows/test.yml/badge.svg)](https://github.com/12306hujunjie/Streamlet/actions/workflows/test.yml) [![codecov](https://codecov.io/gh/12306hujunjie/Streamlet/branch/main/graph/badge.svg)](https://codecov.io/gh/12306hujunjie/Streamlet) [![PyPI](https://img.shields.io/pypi/v/streamlet-py.svg)](https://pypi.org/project/streamlet-py/) [![Python](https://img.shields.io/pypi/pyversions/streamlet-py.svg)](https://pypi.org/project/streamlet-py/) [![License](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/12306hujunjie/Streamlet/blob/main/LICENSE)

**通用 Python 并发韧性流水线**——把普通 `def` / `async def` 函数拼成流程，自动接管同步/异步混排、并发限流、原生 AnyIO 超时与重试、节点兜底、Pydantic 输入输出校验、运行期状态共享与基于 `run_id` 的进度观测。

写数据处理脚本、接口聚合或 AI Agent 流水线时，业务本身往往只有几十行函数，真正把代码写乱的是到处重复的并发限流、重试循环、超时取消、异常降级、跨步传值、入参出参校验与外部进度追踪。Streamlet 仅用 **6 个纯正交控制流节点**（`@node`、`>>`、`parallel`、`each`、`route`、`loop`）搭配 **`@node(fallback=...)` / `.with_fallback(...)` 节点级兜底**、**`ctx.state` 运行期状态**与按需挂载的 **`EventSink` / `RunTracker`**，让你把普通 Python 函数直接拼成清晰可靠的流水线，本地零服务依赖即可开箱运行。

## 核心特色

- **6 个正交控制流节点，唯一运算符 `>>`**：`@node` 包装普通函数（同步、异步、可调用实例、类构造器与 `functools.partial` 均可），用 `>>` 串联、`parallel()` 并行、`each()` 批量并发限流、`route(..., key=..., default=...)` 透传条件分支、`loop(..., on_exhausted=...)` 有界循环。
- **固定内核流水线 + 节点级 `fallback`**：每个节点固定经过 `Fallback → 用户 Middlewares → Retry → Timeout → Validation → Executor`。超时与总预算完全基于原生 AnyIO `CancelScope`，业务 `TimeoutError` 绝不被误判，外层取消始终优先。
- **轻量 3 依赖 + 扁平上下文**：仅依赖 `anyio`、`immutables`、`pydantic`；节点内通过 `current_context()` 直接读取扁平字段（`run_id`、`flow_name`、`node_name`、`node_path`、`attempt`、`last_error`、`args`、`kwargs`、`state`）与实时 `remaining_timeout()` / `is_cancelled()`。
- **开箱即用的 Pydantic 校验与自愈重试**：自动按类型注解做入参/出参校验与类型转换，支持 `@node(validate=False)` 逐节点关闭；配合 `RetryPolicy(retry_on=(OutputValidationError,))`，在重试时通过 `current_context().last_error` 读取上次校验错误完成自愈。
- **4 个极简协议接缝**：无需继承基类即可按需挂载 `EventSink`（实时 SSE / 日志 / `RunTracker`）、`Middleware`（含 `CheckpointMiddleware`）、`StateStore`（默认 `MemoryStore`）与 `NodeExecutor`（含远程 Worker 派发）。

## 30 秒快速开始

安装（支持 Python 3.10–3.14）：

```bash
uv add streamlet-py
# 或使用 pip
pip install streamlet-py
```

写下你的第一条流水线——同步函数和异步函数可以直接混排，内置 `@node(retry=..., timeout=...)` 重试超时和 `each(..., concurrency=...)` 并发限流，既能 `.run()` 同步运行，也能 `await .arun()` 异步运行：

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

用 `parallel(a, b)` 同时跑多个分支：当下游必填参数个数刚好等于并行分支数（或仅接收 `*args`）时，Streamlet 会自动把结果拆开传给下游；如需整体接收结果 `tuple`，用单参即可。用 `each(fn, concurrency=...)` 对列表里的每条数据并发处理并控制并发上限（同时受 `Runtime(concurrency=...)` 取最小值保护）：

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

### 2. 条件分支 `route(..., key=..., default=...)` 与透传上游对象

用 `route(branches, *, key=..., default=...)` 通过 `key` 提取路由键，同时把原始上游对象直接透传给命中的分支——放进 `each(..., concurrency=4)` 并发批量路由零串单，且每个分支节点都能保持纯函数独立单测：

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


route_flow = load_user.with_options(name="load") >> route(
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
- `fallback` 支持 0 参默认值或 1 参 `ErrorRecord`（同步或 `async def` 均可），并通过 `current_context().args` / `.kwargs` 读取原始入参，用 `isinstance(err.exception, ...)` 精准判断进程内异常类型；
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
    raw = current_context().args[0]
    is_val = isinstance(err.exception, ValueError)
    return f"fallback({err.node_name}, raw={raw}):{is_val}"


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

直接给节点写上 Pydantic 模型和类型注解，Streamlet 会自动校验并转换输入输出；当模型或外部接口返回格式不合法的数据触发 `OutputValidationError` 时，在 `RetryPolicy` 中声明重试该异常，并在重试时通过 `current_context().last_error` 读取上一次校验失败信息完成自愈修正：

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
    last_err = current_context().last_error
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

### 5. 循环迭代与动态子流调用（`state=` 共享状态）

用 `loop(body, until=..., max_steps=..., on_exhausted="return" | "raise")` 做有上限的循环（`until` 谓词内可安全访问 `current_context()`）；如果下一步子流要在运行期动态决定，在 `async def` 节点内通过 `await rt.arun_with(sub, args=..., state=ctx.state)` 即可让子流以**独立 `run_id`** 运行并共享父流的 `ctx.state`（如需追踪父子关系，可通过 `metadata={"parent_run_id": ctx.run_id}` 传递；禁止在同一调用链中复用正在运行的 `run_id`）：

```python
from streamlet import Runtime, current_context, loop, node


@node
def improve(score: int) -> int:
    return score + 25


# 循环直到分数达到 80（最多 10 轮），或固定运行 3 轮
assert loop(improve, until=lambda s: s >= 80, max_steps=10).run(10) == 85
assert loop(improve, max_steps=3).run(0) == 75

rt = Runtime()


@node
async def notify(channel: str, msg: str) -> str:
    prefix = await current_context().state.get("prefix", "")
    return f"{prefix}sent[{channel}]:{msg}"


@node
async def dynamic_plan(urgent: bool, msg: str) -> str:
    ctx = current_context()
    await ctx.state.set("prefix", "ALERT:")
    channel = "SMS" if urgent else "EMAIL"
    return await rt.arun_with(
        notify,
        args=(channel, msg),
        metadata={"parent_run_id": ctx.run_id},
        state=ctx.state,
    )


assert rt.run(dynamic_plan, True, "done") == "ALERT:sent[SMS]:done"
```

### 6. 按 `run_id` 观测进度（`RunTracker`）与自定义事件接收器

通过 `Runtime(store=store, events=[RunTracker(store), ...])` 按需接入 10 类正交生命周期事件（`flow.*` 4 类 + `node.*` 6 类；单个 `EventSink` 抛异常会被隔离记告警，不影响主流程；未挂载时热路径零分配）。`RunTracker(store)` 显式接收 `StateStore`，每条事件都是一次单键 JSON 盲写，且同 `run_id` 重跑会自动清空旧追踪命名空间：

```python
import anyio
from streamlet import Runtime, node
from streamlet.events import RunTracker
from streamlet.storage import MemoryStore


@node
def fetch(x: int) -> int:
    return x + 1


@node
def scale(x: int) -> int:
    return x * 10


store = MemoryStore()
tracker = RunTracker(store)
rt = Runtime(concurrency=4, store=store, events=[tracker])


async def main() -> None:
    out = await rt.arun_with(fetch >> scale, args=(4,), run_id="job-42")
    assert out == 50

    # 随时按 run_id 拉取 Flow + Node 完整快照
    snap = await tracker.get_run("job-42")
    assert snap is not None and snap.status == "succeeded" and snap.output == 50
    assert snap.nodes["/s0/@fetch"].output == 5
    assert snap.nodes["/s1/@scale"].output == 50


anyio.run(main)
```

需要实时 SSE 推送（约 20 行）、结构化日志（约 10 行）、远程 Worker 执行器或无侵入单元测试 `MockExecutor` 时，可直接复用 **[插件开发指南](https://github.com/12306hujunjie/Streamlet/blob/main/docs/%E6%8F%92%E4%BB%B6%E5%BC%80%E5%8F%91%E6%8C%87%E5%8D%97.md)** 中的即拷贝配方。

## 完整示例：订单风控、透传路由与进度快照

下面用一个完整示例展示日常业务编排：接收原始订单字典做 Pydantic 校验 → 并行计算风控分与 VIP 资格 → 用 `route(..., key=..., default=...)` 直接透传订单到审批分支 → 并发履约每个商品并用 `with_fallback(lambda err: err)` 隔离单件缺货错误，同时通过 `RunTracker` 观测 `run_id` 执行快照：

```python
import anyio
from pydantic import BaseModel

from streamlet import ErrorRecord, Runtime, each, node, parallel, route
from streamlet.events import RunTracker
from streamlet.storage import MemoryStore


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
    store = MemoryStore()
    tracker = RunTracker(store)
    rt = Runtime(concurrency=4, store=store, events=[tracker])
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
    assert "/s3/r0/@fulfill_order" in snap.nodes

    res_rej = await rt.arun(
        order_pipeline,
        {"order_id": "ORD-2", "amount": 1200, "items": ["SKU-1"]},
    )
    assert res_rej == {"order_id": "ORD-2", "status": "manual_review"}


anyio.run(main)
```

## 文档导航

- **[API 参考手册](https://github.com/12306hujunjie/Streamlet/blob/main/docs/API%E5%8F%82%E8%80%83.md)**：全部 17 个顶层导出与 45 个子模块公开符号速查——`@node(validate=...)`、`with_options`、`with_fallback`、6 节点编排、扁平 `FlowContext`、`Runtime.run_with(..., state=...)`、超时语义表、`RunTracker`、`CheckpointMiddleware` 与完整异常表。
- **[插件开发指南](https://github.com/12306hujunjie/Streamlet/blob/main/docs/%E6%8F%92%E4%BB%B6%E5%BC%80%E5%8F%91%E6%8C%87%E5%8D%97.md)**：4 个零继承协议接缝（`EventSink`、`Middleware`、`StateStore`、`NodeExecutor`）与即拷贝配方——20 行实时 SSE Sink、10 行 Logging Sink、断点续跑与 JSON 存储、基于 `spec.ref` + `resolve_node_ref` 的远程执行器，以及 `MockExecutor` 测试配方。
- **[核心架构设计文档](https://github.com/12306hujunjie/Streamlet/blob/main/docs/%E6%A0%B8%E5%BF%83%E6%9E%B6%E6%9E%84%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3.md)**：20 文件零环微内核分层、固定内核流水线、PEP 562 惰性门面与 8 线程并发冷导入死锁根因、4 条导入规则与 2 个友元私有符号白名单（供维护者与深度定制者查阅）。

## 本地开发与测试

```bash
uv sync --group dev
uv run --frozen pytest --cov=streamlet --cov-branch
uv run --frozen ruff check src/ tests/ && uv run --frozen mypy --strict src/ tests/typecheck/
```

## 许可证

MIT — 详见 [LICENSE](https://github.com/12306hujunjie/Streamlet/blob/main/LICENSE)。
