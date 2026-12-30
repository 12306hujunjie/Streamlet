# Streamlet

[![Tests](https://github.com/12306hujunjie/Streamlet/actions/workflows/test.yml/badge.svg)](https://github.com/12306hujunjie/Streamlet/actions/workflows/test.yml) [![codecov](https://codecov.io/gh/12306hujunjie/Streamlet/branch/main/graph/badge.svg)](https://codecov.io/gh/12306hujunjie/Streamlet) [![PyPI](https://img.shields.io/pypi/v/streamlet-py.svg)](https://pypi.org/project/streamlet-py/) [![Python](https://img.shields.io/pypi/pyversions/streamlet-py.svg)](https://pypi.org/project/streamlet-py/) [![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**通用 Python 并发韧性流水线**——把普通 `def` / `async def` 函数拼成流程，自动接管同步/异步混排、并发限流、超时重试、节点兜底、Pydantic 输入输出校验与运行期状态共享。

写数据处理脚本、接口聚合或 AI Agent 流水线时，业务本身往往只有几十行函数，真正把代码写乱的是到处重复的并发限流、重试循环、超时取消、异常降级、跨步传值和入参出参校验。Streamlet 仅用 **6 个纯正交控制流节点**（`@node`、`>>`、`parallel`、`each`、`route`、`loop`）搭配 **`Node(fallback=...)` 节点级兜底**与 **`ctx.state` 运行期状态**，让你把普通 Python 函数直接拼成清晰可靠的流水线，本地零服务依赖即可开箱运行。

## 核心特色

- **6 个正交控制流节点，唯一运算符 `>>`**：`@node` 包装普通函数，用 `>>` 串联、`parallel()` 并行、`each()` 批量并发限流、`route()` 条件分支、`loop()` 有界循环，概念极少、语义直观、无隐式语法糖。
- **节点级统一容错 `fallback`**：通过 `@node(fallback=...)` 或 `node.with_fallback(...)` 声明 0 参或 1 参（接收 `ErrorRecord`）同步/异步兜底函数；重试耗尽、超时、校验失败或业务异常都能平滑降级，批量处理时返回 `None` 或 `ErrorRecord` 即可轻松实现部分失败容忍。
- **跨步状态 `ctx.state`**：通过 `current_context().state`（异步 `await ctx.state.get/set/...`，同步 `ctx.state.get_sync/set_sync/...`）在同一次运行的任意步骤与并发分支间安全共享数据，底层复用统一的 `StateStore`（默认有界 LRU `MemoryStore`），按 `run_id` 自动隔离。
- **同步与异步无缝混排 + Pydantic 自愈**：`def` 与 `async def` 随意混排，自动按类型注解做入参/出参校验；配合 `RetryPolicy`，当模型返回格式不合法时自动读取 `ctx.node.last_error` 完成自愈重试。
- **保留普通 Python 函数体验 & 按需扩展**：被 `@node` 装饰的函数保留完整类型提示，通过 `.fn` 随时独立单测；需要追踪、断点缓存、自定义存储或 GPU/多进程派发时通过 5 个 1 对 1 扩展包按需挂载。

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

用 `parallel(a, b)` 同时跑多个分支：当下游必填参数个数刚好等于并行分支数（或仅接收 `*args`）时，Streamlet 会自动把结果拆开传给下游；如需整体接收结果 `tuple`，用单参或给后续参数设默认值即可。用 `each(fn, concurrency=...)` 对列表里的每条数据并发处理并控制并发上限：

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

### 2. 条件分支与 `ctx.state` 跨步共享状态

用 `route({key: branch}, default=...)` 按上一步返回值走不同分支；需要跨步共享数据时，在任意节点通过 `current_context().state` 读写当前运行的隔离状态（`async def` 用 `await ctx.state.get/set`，普通 `def` 用 `ctx.state.get_sync/set_sync`），并用 `.with_name(...)` 给复用节点起清晰路径名：

```python
from streamlet import current_context, node, route


@node
def load_user(user_id: str) -> str:
    user = {"id": user_id, "tier": "vip" if user_id.startswith("v") else "std"}
    current_context().state.set_sync("user", user)
    return user["tier"]


@node
async def vip_channel() -> str:
    user = await current_context().state.get("user")
    return f"priority:{user['id']}"


@node
def std_channel() -> str:
    user = current_context().state.get_sync("user")
    return f"normal:{user['id']}"


route_flow = load_user.with_name("load") >> route(
    {"vip": vip_channel},
    default=std_channel,
)
assert route_flow.run("v-01") == "priority:v-01"
assert route_flow.run("u-99") == "normal:u-99"
```

### 3. 节点级容错 `fallback`、条件重试、超时与批量部分失败

用 `@node(retry=..., timeout=..., fallback=...)` 或 `.with_fallback(...)` 把重试、超时与降级收口在节点上：
- `RetryPolicy(retry_if=...)` 按状态码精准过滤可重试异常（例如只重试 429/503，400 立刻停止）；
- `fallback` 支持 0 参默认值或 1 参 `ErrorRecord`（同步或 `async def` 均可），处于重试与校验最外层，重试耗尽/超时/校验失败均可平滑兜底；
- 在 `each()` / `parallel()` 批量场景下，`with_fallback(lambda err: err)` 或 `with_fallback(lambda: None)` 即可实现优雅的部分失败隔离：

```python
from streamlet import ErrorRecord, RetryPolicy, each, node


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


def recover_parse(err: ErrorRecord) -> str:
    return f"fallback({err.node_name}):{err.matches(ValueError)}"


@node(fallback=recover_parse)
def parse_positive(x: int) -> int:
    if x < 0:
        raise ValueError(f"negative: {x}")
    return x * 10


assert flaky_api.run(5) == 10
assert parse_positive.run(-3) == "fallback(parse_positive):True"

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

### 5. 循环迭代与动态子流调用

用 `loop(body, until=..., max_steps=...)` 做有上限的循环；如果下一步子流要在运行期动态决定（例如 Agent 按条件规划后续步骤），在 `async def` 节点内直接 `await subflow.arun(...)` 即可强类型传参并执行（需要共享当前 `run_id` 与 `ctx.state` 时，用 `await subflow.arun_with(args=(...), run_id=current_context().run_id)`，即使在 `Runtime(concurrency=N)` 下也能安全并发重入、零死锁）：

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

### 6. 运行时配置、覆盖、测试与自定义中间件

用 `Runtime` 统一注入存储后端（`store=`）、并发上限与中间件，用 `rt.override(...)` 派生不同环境配置，用 `with rt:` + `flow.run_with(...)`（或 `rt.run_with(...)`）传入 `run_id` 与 `metadata`；需要给节点注入依赖（数据库连接、API 客户端等）时，直接使用强类型的 Python 工厂闭包或模块级 `ContextVar`；如需无侵入替换已有节点（含远端/GPU 标签节点），可使用 [插件开发指南中的 `MockExecutor` 测试配方](docs/插件开发指南.md#4-实用插件配方业务流单元测试工厂闭包注入与-mockexecutor)：

```python
from typing import Any

from streamlet import Node, Runtime, current_context, node
from streamlet.plugins import NextCall, NodeCall
from streamlet.runtime import default_middlewares

trace: list[str] = []


class TraceMiddleware:
    async def __call__(self, call: NodeCall, call_next: NextCall) -> Any:
        trace.append(f"{call.run_id}:{call.spec.name}")
        return await call_next(call)


def make_formatter(prefix: str) -> Node[[str], str]:
    @node(name="format_order")
    def format_order(order_id: str) -> str:
        env = str(current_context().metadata.get("env", "dev"))
        return f"{env}:{prefix}:{order_id}"

    return format_order


base_rt = Runtime(
    concurrency=4,
    middlewares=default_middlewares(before_retry=[TraceMiddleware()]),
)
prod_rt = base_rt.override(concurrency=8)
formatter = make_formatter("PROD")

with prod_rt:
    out = formatter.run_with(
        args=("ORD-7",),
        run_id="req-1",
        metadata={"env": "prod"},
    )
assert out == "prod:PROD:ORD-7"
assert trace == ["req-1:format_order"]
```

## 完整示例：订单风控与批量履约流水线

下面用一个完整示例串起常见业务流程：接收原始订单字典做 Pydantic 校验并存入 `ctx.state` → 并行计算风控分与 VIP 资格 → 按规则分流审批 → 并发履约每个商品并用 `with_fallback(lambda err: err)` 隔离单件缺货错误：

```python
from pydantic import BaseModel

from streamlet import (
    ErrorRecord,
    Runtime,
    current_context,
    each,
    node,
    parallel,
    route,
)


class Order(BaseModel):
    order_id: str
    amount: float
    items: list[str]
    vip: bool = False


@node
def parse_order(order: Order) -> Order:
    current_context().state.set_sync("order", order)
    return order


@node
def risk_score(order: Order) -> int:
    return 15 if order.amount < 500 else 85


@node
def check_vip(order: Order) -> bool:
    return order.vip


@node
def decide(score: int, is_vip: bool) -> str:
    return "approve" if score < 50 or is_vip else "reject"


@node
def extract_items() -> list[str]:
    order: Order = current_context().state.get_sync("order")
    return order.items


@node
def fulfill_item(sku: str) -> str:
    if sku.startswith("OOS"):
        raise LookupError(f"out of stock: {sku}")
    return f"shipped:{sku}"


@node
def build_receipt(outcomes: list[str | ErrorRecord]) -> dict[str, object]:
    order: Order = current_context().state.get_sync("order")
    return {
        "order_id": order.order_id,
        "shipped": [item for item in outcomes if isinstance(item, str)],
        "failed": [
            item.message for item in outcomes if isinstance(item, ErrorRecord)
        ],
    }


@node
def reject_order() -> dict[str, object]:
    order: Order = current_context().state.get_sync("order")
    return {"order_id": order.order_id, "status": "manual_review"}


order_pipeline = (
    parse_order
    >> parallel(risk_score, check_vip)
    >> decide
    >> route(
        {
            "approve": (
                extract_items
                >> each(fulfill_item.with_fallback(lambda err: err), concurrency=4)
                >> build_receipt
            ),
        },
        default=reject_order,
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

- **[API 参考手册](docs/API参考.md)**：全部 17 个顶层导出与日常接口速查——`@node` / `with_name` / `with_fallback`、6 节点编排、`ctx.state`、`Runtime`、重试/超时/校验与完整异常表。
- **[插件开发指南](docs/插件开发指南.md)**：手把手使用 5 大 1 对 1 扩展包——中间件（含内置 `FallbackMiddleware`、`RunTrackerMiddleware`、`CheckpointMiddleware`）、存储后端（`StateStore`）、序列化器（`Serializer`）、自定义执行器（多进程/GPU 标签路由）与整图运行器（`FlowRunner`）。
- **[核心架构设计文档](docs/核心架构设计文档.md)**：40 文件 L0–L9 零环分层架构、9 文件 0 `Protocol` 纯净 `nodes/` 包与 6 个正交节点、零编译期 `_CallArity` + `_ParallelOutput` 运行时分发、原生 `threading.Event` 取消与纯 DIP 装配设计（供维护者与深度定制者查阅）。

## 本地开发与测试

```bash
uv sync --group dev
uv run --frozen pytest --cov=streamlet --cov-branch
uv run --frozen ruff check src/ tests/ && uv run --frozen mypy src/streamlet/ tests/typecheck/
```

## 许可证

MIT — 详见 [LICENSE](LICENSE)。
