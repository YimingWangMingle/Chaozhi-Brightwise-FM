# UCI 液压系统传感器数据

这里有一个可以接入 Simons 主语料的工业样例。它适合测试高频多变量输入和文件读取。所有周期都来自同一台实验台，单独使用这份数据无法评估通用预测能力。

## 来源、署名与处理

- 原作者为 Nikolai Helwig、Eliseo Pignanelli、Andreas Schütze。原始数据由 ZeMA gGmbH 采集，2015 年收录于 UCI Machine Learning Repository。
- 数据集为 [Condition monitoring of hydraulic systems](https://doi.org/10.24432/C5CW21)。可查看 [UCI 说明](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems) 或[下载原始 ZIP](https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip)。
- 原始及本目录整理的数据按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 提供。转交数据时请保留原作者、出处、许可链接和处理说明。
- 本次将原始矩阵的行转换为独立周期，保留 7 路 100 Hz 通道，依次为压力 PS1 至 PS6 和电机功率 EPS1。转换为 float32 及 Parquet，未做标准化、插补、跨周期拼接或降采样。10 Hz、1 Hz 通道和设备状态标签未写入训练输入。
- 每个周期 60 秒，单通道 6,000 步。每条记录的 `target` 为 `[7, 6000]`，`freq` 为 `10ms`。这七个传感器是同时观测到的变量，未来值不可提前提供给模型。

## 已验证的数据

| 文件 | 原始行号（从 1 开始） | 周期 | 标量观测值 |
|---|---:|---:|---:|
| `data/univariate/uci-hydraulics-100hz/train-00000.parquet` | 1–1,984 | 1,984 | 83,328,000 |
| `data/holdout/uci-hydraulics-100hz/validation-00000.parquet` | 1,985–2,205 | 221 | 9,282,000 |

按原始行序留出约 10% 是本次试验的约定。原始文件没有提供可证明跨周期连续的时间戳。这是同一台设备的内部验证，不能当作独立设备测试。

本地已通过 PyArrow 回读全部 2,205 条记录，验证通道数、长度、浮点类型、有限值、编号和频率。对两个分区各抽查 4 个周期的全部 7 路，逐值比对原始文本转为 float32 的结果。一共 2,205 个不同的整条张量，两个分区没有完全相同的张量。相似工况仍会出现。此检查未覆盖跨库逐值查重。

## 本项目的接入方式

运行 `get_uci.py` 后，`brightwise/prepare.py` 会调用 `brightwise/hydraulics.py`，将验证集移入独立的 `data/holdout` 目录。所有原始文件的哈希值见 [UCI 数据锁定清单](../uci_sha256.json)，训练和验收步骤见[项目说明](../README.md)。
