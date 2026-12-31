# BrightWise-100M 与 Simons-297M 直接对比

2026 年 12 月 31 日，在同一张 A100 80 GB 上复测了 [BrightWise-100M](https://huggingface.co/Mingle0228/BrightWise-100M/tree/186086596ce348e3a5cf265b8d5dd5ba465dff34) 和 [Simons-297M](https://huggingface.co/abel-lab/Simons-297M/tree/0a888f99c999740f85e6437915b0a5055eb99ed7)。两款模型均使用原有权重和各自的默认预测设置，未在测试数据上微调。两边共享完全相同的历史输入和未来标签。

| 测试组 | 单通道窗口 | BrightWise 平均相对 MAE | Simons 平均相对 MAE | BrightWise 相对 Simons |
|---|---:|---:|---:|---:|
| UCI 内部验收 | 1,923 | 0.3620 | 0.3874 | 低 6.54% |
| ETT 外部对照 | 2,100 | 0.6709 | 0.6656 | 高 0.80% |

BrightWise 在气体传感器和液压设备上误差较低，Simons 在两项用电预测上误差较低。ETT 中前三项的差距均小于 0.25%，第四项 Simons 的误差更低。用电与传感器的结果提示模型选择需要看具体场景。

## 逐项结果

下表为预测中位数与真实值之间的平均绝对误差（MAE），使用每份数据的原始量纲，越小越好。每行只比较同一份数据，最后一列用 BrightWise 的 MAE 除以 Simons 的 MAE 再减 1。负数表示 BrightWise 的误差更低。

| 数据 | 窗口 | 历史 → 预测 | BrightWise MAE | Simons MAE | 变化 |
|---|---:|---:|---:|---:|---:|
| UCI 家庭电器用电 | 14 | 2,016 → 144 | 39.3284 | 38.9315 | +1.02% |
| UCI 城市三区负荷 | 42 | 2,016 → 144 | 431.0706 | 417.2317 | +3.32% |
| UCI 气体传感器 | 320 | 4,096 → 96 | 12.2213 | 13.7834 | −11.33% |
| UCI 液压设备 | 1,547 | 4,096 → 128 | 0.23649 | 0.25806 | −8.36% |
| ETTh1 | 210 | 512 → 96 | 1.42825 | 1.43106 | −0.20% |
| ETTh2 | 210 | 512 → 96 | 2.40615 | 2.40064 | +0.23% |
| ETTm1 | 840 | 512 → 96 | 1.16858 | 1.17084 | −0.19% |
| ETTm2 | 840 | 512 → 96 | 1.83577 | 1.78190 | +3.02% |

计算**组内平均值**时，先对每份数据分别计算相对 MAE，即模型 MAE 除以沿用最后一个观测值的 MAE。然后在组内对四个相对 MAE 取算术平均。最后以 Simons 的组内平均值为分母比较两个模型。先前的 63.8% 是 BrightWise 相对于重复末值的降幅，和这里的模型间降幅使用不同参照。

## 评测范围与限制

- UCI 使用[原验收协议](../brightwise/evaluate.py)，每个通道单独预测，无外部协变量。BrightWise 训练时使用过这四个来源的其他时段或周期。留出数据没有提供给训练器，本次四个相对 MAE 与[原始验收结果](evaluation.json)完全一致。
- [ETT 数据](https://github.com/zhouhaoyi/ETDataset/tree/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small)来自两台变压器，分别提供每小时和每 15 分钟的记录。它们未列入 BrightWise 训练清单。[Simons 模型说明](https://huggingface.co/abel-lab/Simons-297M#training-data)提到有内部训练数据，无法独立确认每份测试数据对 Simons 都是全新的。
- ETT 使用[常见划分的测试区间](https://github.com/thuml/Time-Series-Library/blob/main/data_provider/data_loader.py)，按每月 30 天计算，从第 16 个月结束到第 20 个月结束。每次输入最近 512 步，预测接下来互不重叠的 96 步。七列分别作为单变量，小时序列每列 30 个窗口，15 分钟序列每列 120 个窗口。按原始量纲合并，数值较大的通道可能对单份 MAE 影响更大。
- 本实验只报告以上八项指定设置下的表现。不同通道和相邻窗口可能相关，样本数不能视为独立试验次数。没有检验统计显著性，也不能推断公开排行榜名次。

## 参数与推理耗时

| 模型 | 参数量 | 每批推理耗时中位数 |
|---|---:|---:|
| BrightWise-100M | 100,082,976 | 26.19 ms |
| Simons-297M | 297,230,368 | 45.81 ms |

采用 PyTorch 2.8.0+cu128，单张 A100-SXM4-80GB，每批 16 条历史长度 4,096 的单变量序列，预测未来 96 步的九个分位数。对气体传感器首批输入预热 3 次，再用 CUDA 同步计时 10 次，排除加载模型和读取磁盘时间。BrightWise 参数量约为 Simons 的 33.7%，本设置下单批耗时低约 42.8%。换硬件、批量或长度后需要重新测量。

## 复现

按[主说明](../README.md)安装依赖并准备 UCI 留出数据及数据清单。复现只需要这些文件、正式模型与验收报告，无需重新训练。以下命令在运行目录执行，`CODE` 指向本仓库，`BW_PYTHON` 指向已安装依赖的 Python。若尚未在运行目录放入验收产物，可先从公开仓库下载。

```bash
"$BW_PYTHON" -c 'from huggingface_hub import snapshot_download; snapshot_download("Mingle0228/BrightWise-100M", revision="186086596ce348e3a5cf265b8d5dd5ba465dff34", local_dir="artifacts/BrightWise-100M")'
"$BW_PYTHON" "$CODE/get_simons_297m.py"
"$BW_PYTHON" "$CODE/get_ett.py"
"$BW_PYTHON" "$CODE/brightwise/compare.py" --device cuda
```

输出保存至 `artifacts/comparison.json`。本次[完整结果](comparison.json)包含权重摘要、数据版本、预测区间覆盖率、分位数损失、推理耗时和每份数据的基线。
