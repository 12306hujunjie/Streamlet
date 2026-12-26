# Streamlet

[![Tests](https://github.com/12306hujunjie/Streamlet/actions/workflows/test.yml/badge.svg)](https://github.com/12306hujunjie/Streamlet/actions/workflows/test.yml) [![codecov](https://codecov.io/gh/12306hujunjie/Streamlet/branch/main/graph/badge.svg)](https://codecov.io/gh/12306hujunjie/Streamlet) [![PyPI](https://img.shields.io/pypi/v/streamlet-py.svg)](https://pypi.org/project/streamlet-py/) [![Python](https://img.shields.io/pypi/pyversions/streamlet-py.svg)](https://pypi.org/project/streamlet-py/) [![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> **v3 重构进行中**（v2 历史版本保留于 git tag `v2.0.0b1`）。

**Streamlet** 是一个面向 Python 3.10–3.14 的**声明式代数 DAG 工作流微内核**：
- 用普通 Python 函数与零方法链表达式组合工作流（顺序、并行、动态映射、路由、异常兜底、故障隔离、有界循环、人工暂停与动态子流）；
- 核心专注“不可变表达式树 + 零反射静态校验 + 确定性 `step_path` + 纯确定性异步求值器 + 5 条正交 SPI”；
- 不重造分布式基础设施，通过薄适配对接 `anyio`、`ProcessPoolExecutor`、Ray、Dask、Celery/Taskiq、Prefect 3、Temporal、SQLite/PostgreSQL 与 OpenTelemetry。

## 文档索引

- **[核心架构设计文档（SSOT）](docs/核心架构设计文档.md)**：系统核心不变量、多视角架构图、5 条 SPI 契约与权衡分析、主流生态兼容性矩阵及故障处理语义。

## 许可证

MIT — 详见 [LICENSE](LICENSE)。
