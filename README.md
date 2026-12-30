# Streamlet

[![Tests](https://github.com/12306hujunjie/Streamlet/actions/workflows/test.yml/badge.svg)](https://github.com/12306hujunjie/Streamlet/actions/workflows/test.yml) [![codecov](https://codecov.io/gh/12306hujunjie/Streamlet/branch/main/graph/badge.svg)](https://codecov.io/gh/12306hujunjie/Streamlet) [![PyPI](https://img.shields.io/pypi/v/streamlet-py.svg)](https://pypi.org/project/streamlet-py/) [![Python](https://img.shields.io/pypi/pyversions/streamlet-py.svg)](https://pypi.org/project/streamlet-py/) [![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**通用 Python 并发韧性流水线**——把普通 `def` / `async def` 函数拼成流程，自动接管同步/异步混排、并发限流、超时重试、Pydantic 输入输出校验与故障隔离。

写数据处理脚本、接口聚合或 AI Agent 流水线时，业务本身往往只有几十行函数，真正把代码写乱的是到处重复的并发限流、重试循环、超时取消、异常兜底和入参出参校验。Streamlet 让你直接用 `@node` 和几个直观组合函数把普通函数拼成流程，本地零服务依赖即可开箱运行，需要接入追踪日志、结果缓存或自定义执行器时也能按需扩展。

## 核心特色

- **函数直接拼成流程**：用 `>>` 串联、`parallel()` / `[a, b]` 并行、`each()` / `[fn, ...]` 批量并发限流、`route()` / `{k: b}` 条件分支、`|` 异常兜底、`loop()` 循环，以及 `alias()` + `.output` 跨步引用前面步骤的结果。
- **同步与异步无缝混排**：`def` 与 `async def` 函数随意混用，内置并发上限、单步超时、整条流程超时与指数退避重试，不再手写信号量和重试样板代码。
- **开箱即用的 Pydantic 校验与输出自愈**：直接根据函数类型注解自动校验和转换输入输出；配合 `RetryPolicy`，当模型返回格式不合法时自动重试直到输出合格。
- **保留普通 Python 函数体验**：被 `@node` 装饰的函数保留完整类型提示，通过 `.fn` 随时独立做单元测试。
- **按需扩展，不改业务代码**：本地直接运行；需要时通过中间件或执行器插件即可挂载追踪日志、缓存断点、多进程/GPU 派发或人工审批等自定义步骤。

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

用 `parallel(a, b)`（或内联简写 `[a, b]`）同时跑多个分支：当下游必填参数个数刚好等于并行分支数时，Streamlet 会自动把结果拆开传给下游（**提示**：待解包接收并行结果的参数勿设默认值；如需整体接收结果 `tuple`，用单参或给后续参数设默认值即可）；用 `each(fn, concurrency=...)`（或简写 `[fn, ...]`）对列表里的每条数据并发处理并控制并发上限：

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

# 也可以用简写 [fn, ...] 配合 Runtime(concurrency=...) 统一限流
assert Runtime(concurrency=2).run(batch_ids >> [user_flow, ...]) == [
    "user-1:10",
    "user-2:20",
    "user-3:30",
    "user-4:40",
]
```

### 2. 条件分支与跨步引用上游结果

用 `route({key: branch}, default=...)` 按上一步返回值走不同分支；如果后面步骤还要用到前面某一步的结果，用 `alias()` 给步骤起个别名，再用 `.output` 直接传参即可：

```python
from streamlet import alias, node, route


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


loaded = alias("user", load_user)
route_flow = (
    loaded
    >> classify
    >> route(
        {"vip": vip_channel(user=loaded.output)},
        default=std_channel(user=loaded.output),
    )
)
assert route_flow.run("v-01") == "priority:v-01"
assert route_flow.run("u-99") == "normal:u-99"
```

### 3. 故障隔离 `safe()`、异常兜底、条件重试与超时

用 `@node(retry=..., timeout=...)` 给不稳定接口加重试和超时，通过 `RetryPolicy(retry_if=...)` 按状态码等条件精准过滤可重试异常（例如只重试 429/503，400 立刻停止）；用 `|` 指定异常兜底并用 `CAUGHT_ERROR` 拿到出错详情；在批量处理中用 `safe()` 把单条失败包成 `Result`，搭配 `unwrap_or()` / `unwrap_error()` 简洁处理结果（如需显式捕获超时或重试耗尽异常，可从 `streamlet.exceptions` 导入 `NodeTimeoutError`、`FlowTimeoutError`、`RetryExhaustedError`）：

```python
from streamlet import CAUGHT_ERROR, ErrorRecord, Result, RetryPolicy, node, safe


class ApiError(RuntimeError):
    def __init__(self, status: int) -> None:
        self.status = status
        super().__init__(f"HTTP {status}")


statuses = [429, 200]


@node(
    retry=RetryPolicy(
        max_attempts=3,
        delay_seconds=0.0,
        retry_if=lambda e: isinstance(e, ApiError) and e.status in (429, 503),
    ),
    timeout=1.0,
)
def flaky_api(x: int) -> int:
    code = statuses.pop(0)
    if code >= 400:
        raise ApiError(code)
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
assert (
    (parse_positive | {ValueError: fallback(err=CAUGHT_ERROR)}).run(-3)
    == "fallback(-3):True"
)

# safe() 把成功或失败都包装成 Result，用 unwrap_or() / unwrap_error() 处理
results: list[Result[int]] = [
    safe(parse_positive).run(-1),
    safe(parse_positive).run(4),
]
assert results[0].unwrap_or(0) == 0
assert results[0].unwrap_error().matches(ValueError)
assert results[1].unwrap_or(0) == 40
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
        delay_seconds=0.0,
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

### 5. 循环迭代与动态子流

用 `loop(body, until=..., max_steps=...)` 或 `body * n` 做有上限的循环；如果下一步流程要在运行时临时决定（例如 Agent 按条件规划后续步骤），节点直接返回一个新的 `Flow` 即可自动衔接执行：

```python
from streamlet import Flow, loop, node


@node
def improve(score: int) -> int:
    return score + 25


# 循环直到分数达到 80（最多 10 轮）
assert loop(improve, until=lambda s: s >= 80, max_steps=10).run(10) == 85
assert (improve * 3).run(0) == 75


@node
def notify(msg: str) -> str:
    return f"sent:{msg}"


@node
def dynamic_plan(urgent: bool) -> Flow[str]:
    tag = "SMS" if urgent else "EMAIL"
    return notify(msg=f"[{tag}] done")


assert dynamic_plan.run(True) == "sent:[SMS] done"
```

### 6. 运行时配置、覆盖、测试与自定义中间件

用 `Runtime` 统一注入共享资源、并发上限与中间件，用 `rt.override(...)` 派生不同环境配置，用 `with rt:` + `flow.run_with(...)`（或 `rt.run_with(...)`）传入 `run_id`、`metadata` 或整条流程超时 `flow_timeout`；编写单元测试时，优先通过 `Runtime(resources=...)` 注入假依赖，如需无侵入替换已有节点（含远端/GPU 标签节点），可使用 [插件开发指南中的 `MockExecutor` 测试配方](docs/插件开发指南.md#51-业务流单元测试配方依赖注入与-mockexecutor)：

```python
from typing import Any

from streamlet import Runtime, current_context, node
from streamlet.plugins import NextCall, NodeCall
from streamlet.runtime import default_middlewares

trace: list[str] = []


class TraceMiddleware:
    async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
        trace.append(f"{call.run_id}:{call.spec.name}")
        return await call_next(call)


@node
def format_order(order_id: str) -> str:
    ctx = current_context()
    prefix = str(ctx.resource("prefix"))
    env = str(ctx.metadata.get("env", "dev"))
    return f"{env}:{prefix}:{order_id}"


base_rt = Runtime(
    resources={"prefix": "DEV"},
    middlewares=default_middlewares(before_retry=[TraceMiddleware()]),
)
prod_rt = base_rt.override(resources={"prefix": "PROD"})

with prod_rt:
    out = format_order.run_with(
        args=("ORD-7",),
        run_id="req-1",
        metadata={"env": "prod"},
        flow_timeout=5.0,
    )
assert out == "prod:PROD:ORD-7"
assert trace == ["req-1:format_order"]
```

## 完整示例：订单风控与批量履约流水线

下面用一个完整示例串起常见业务流程：接收原始订单字典做 Pydantic 校验 → 并行计算风控分与 VIP 资格 → 按规则分流审批 → 并发履约每个商品并隔离单件缺货错误：

```python
from pydantic import BaseModel

from streamlet import Result, Runtime, alias, each, node, parallel, route, safe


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


parsed = alias("order", parse_order)
order_pipeline = (
    parsed
    >> parallel(risk_score, check_vip)
    >> decide(order=parsed.output)
    >> route(
        {
            "approve": (
                extract_items(order=parsed.output)
                >> each(safe(fulfill_item), concurrency=4)
                >> build_receipt(order=parsed.output)
            ),
        },
        default=reject_order(order=parsed.output),
    )
)

rt = Runtime(concurrency=4)
assert rt.run(
    order_pipeline,
    {
        "order_id": "ORD-1",
        "amount": "1200",
        "items": ["SKU-1", "OOS-2", "SKU-3"],
        "vip": True,
    },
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

- **[API 参考手册](docs/API参考.md)**：全部 20 个顶层导出与日常接口速查——`@node`、流程编排、`Runtime` 与上下文、重试/超时/校验、完整异常表。
- **[插件开发指南](docs/插件开发指南.md)**：手把手编写中间件（含内置 `RunTrackerMiddleware`/`CheckpointMiddleware` 与可插拔 `StateStore`/`Serializer`）、自定义执行器（多进程/GPU 标签路由）、整图运行器与自定义流程扩展节点。
- **[核心架构设计文档](docs/核心架构设计文档.md)**：34 文件（L0–L9 无环反转分层、5 个对称扩展包 `serializers/` + `storage/` + `executors/` + `plugins/` + `runners/` 与纯 DIP 装配）统一 `Flow + Node` 节点树设计、代码阅读顺序规范、统一领域语言与并发/超时内部机制（供维护者与深度定制者查阅）。

## 本地开发与测试

```bash
uv sync --group dev
uv run --frozen pytest --cov=streamlet --cov-branch
uv run --frozen ruff check src/ tests/ && uv run --frozen mypy src/streamlet/ tests/typecheck/
```

## 许可证

MIT — 详见 [LICENSE](LICENSE)。
