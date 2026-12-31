# BrightWise-100M

BrightWise-100M 是一个用于时间序列概率预测的独立训练项目。它使用 [Abel AI Lab 的 Simons](https://github.com/Abel-ai-lab/Simons) 架构和训练器，在单张 A100 上从随机初始化开始训练。最终网络有 **100,082,976 个参数**。本仓库保存训练、验收、推理和发布代码。

- [上游版本和许可](UPSTREAM.md) · [训练配置](configs) · [数据来源、处理与署名](docs/sources.md)
- [主语料及协变量清单](simons_files.json) · [新增数据的原始文件校验值](uci_sha256.json) · [验收代码](brightwise/evaluate.py)
- [Hugging Face 公开模型](https://huggingface.co/Mingle0228/BrightWise-100M) · [与 Simons-297M 的直接对比](docs/comparison.md) · [完整对比结果](docs/comparison.json)
- 不提交服务器信息、凭据、原始数据、优化器状态和权重。

## 正式验收结果

单张 A100 80 GB 完成了 94,750 次更新。从启动到验收结束约 57 小时 38 分钟。四个同源留出数据集共 1,923 个单通道预测窗口，等权平均相对 MAE 为 **0.3620**。参照方法在每个预测步重复最后一个观测值。各数据集的误差单位不同，先分别计算相对误差再取平均。

| 留出数据 | 窗口数 | 模型 MAE | 参照 MAE | 相对 MAE | 10%–90% 区间覆盖率 |
|---|---:|---:|---:|---:|---:|
| 家庭电器用电 | 14 | 39.3284 | 141.2698 | 0.2784 | 79.6% |
| 城市三个区域负荷 | 42 | 431.0706 | 4,419.1107 | 0.0975 | 83.0% |
| 气体传感器 | 320 | 12.2213 | 47.1165 | 0.2594 | 80.6% |
| 液压设备 | 1,547 | 0.2365 | 0.2909 | 0.8128 | 83.0% |

四项相对 MAE 都小于 1，等权平均比重复末值的参照方法低约 63.8%。这是同一设备或数据源后续时段的内部验收。家庭电器仅有 14 个窗口，样本有限。[正式验收报告](docs/evaluation.json) 包含原始指标、训练配置和文件校验值。

## 与 Simons-297M 直接对比

两个模型在同一张 A100 上对相同窗口进行预测，按数据集等权计算平均相对 MAE，数值越低越好。

| 测试 | BrightWise-100M | Simons-297M | BrightWise 相对变化 |
|---|---:|---:|---:|
| UCI 同源留出，1,923 个窗口 | 0.3620 | 0.3874 | 降低 6.54% |
| ETT 外部对照，2,100 个窗口 | 0.6709 | 0.6656 | 增加 0.80% |

这次比较使用公开权重，无额外微调。两个模型在每组里各有两项误差较低。ETT 没有列入本项目的训练语料，测试只涉及两台变压器。详见[评测方法、每项成绩与复现步骤](docs/comparison.md)。

## 快速预测

在本仓库根目录执行下列命令。只做推理时，CPU 也可以运行。首次执行会从公开仓库下载模型。离线使用时，将 `--model` 的参数换成包含 `config.json` 和 `model.safetensors` 的本地目录。

```bash
python -m pip install torch==2.8.0 numpy==2.2.6 safetensors==0.6.2 huggingface-hub==0.36.2
python predict.py --model Mingle0228/BrightWise-100M --horizon 96 > forecast.csv
```

第一条预测命令使用内置周期序列演示。换成自己的数据时，CSV 首行为列名，其余行按时间从早到晚排列，每行间隔应相同。用 `--column` 选择需要预测的数值列。空白值作为缺失观测，模型最多读取最近 32,768 步。

```bash
python predict.py --model Mingle0228/BrightWise-100M --csv history.csv --column value --horizon 24 > forecast.csv
```

如果原始数据每小时记录一次，24 步就是未来 24 小时。输出的 `step` 从 1 开始，`p50` 是预测中位数，`p10` 和 `p90` 是两侧的分位数。它们给出模型估计的区间，实际覆盖率随数据而变。

## 训练设计

模型采用 12 层、隐藏宽度 768、12 个注意力头，每 32 步组成一个 patch，最长输入 32,768 步。模型输出 0.1 至 0.9 的九个分位数。前两段先学时间变化规律，第三段加入协变量模块，之后在真实和合成数据上继续学习。

| 配置 | 数据和目标 | 训练器步数区间 | 实际更新数 |
|---|---|---:|---:|
| stage1 | 合成序列，92,995,872 参数主干 | 0 → 20,240 | 20,240 |
| stage1-ext | 继承主干权重并延长训练 | 20,240 → 36,000 | 15,760 |
| stage2 | 合成任务，启用协变量，100,082,976 参数 | 0 → 6,000 | 6,000 |
| stage3 | 混合训练，历史长度从 7,680 变为 32,768 | 8,250 → 55,000 | 46,750 |
| stage4 | 长历史训练，调整历史读取方式 | 49,000 → 55,000 | 6,000 |

共 **94,750 次参数更新**。配置中的起点来自 Simons 分阶段学习率计划。控制器把 stage1 的 23,000 步计划截到 20,240 步，其余各段从上一段的权重开始，重新建立优化器。阶段内恢复会读取优化器和步数。最终按 1:1 合并 stage3 和 stage4 的权重，导出标准 Simons 文件。

此配方参考上游 297M 训练流程，使用新的网络尺寸、单卡微批、较小合成数据池、选定语料和关闭形状聚类的设置。它没有加载 Simons-297M 的预训练权重。上游完整的内部语料、训练规模和成绩均不代表本项目。详见 [Simons 训练说明](vendor/simons/docs/TRAINING.md)。

## 数据安排

- 固定 [Simons-Pretrain 快照](https://huggingface.co/datasets/abel-lab/Simons-Pretrain/tree/19da009c79f88b5e5bc92f8efd34e55f276e007d)，使用 25 个主语料目录、29 个协变量目录，共 167,617 条主记录和 3,240 条协变量记录。记录可含多个通道。目录之间可能涉及相同领域。
- 新增 UCI 家庭用电、城市用电、液压系统和气体传感器四份数据。用电数据各留出最后 28 天，液压系统保留末尾 221 个周期，两组气体实验分别留出最后约 10%。留出部分单独存入 `data/holdout`，不传给训练器。
- [处理后的实际清单](docs/corpus.json) 汇总了 30 个主语料文件、29 个协变量文件、4 个留出文件的行数和 SHA-256。主训练区合计 169,615 条记录，协变量区 3,240 条，留出区 225 条。UCI 部分包含 96,200,278 个训练标量值。
- 后两段使用 Simons 混合采样器，合成部分目标占打包后行数的 40%。这个比例不等于标量观测数占比。协变量有独立的采样和损失配置。
- [基准来源审核清单](docs/benchmark_exclusions.json) 用来人工比对来源。没有做跨所有语料的逐值查重，不承诺公开基准完全无重叠。

## 复现步骤

使用 Linux、Python 3.11 或 3.12、单张 80 GB A100、支持 CUDA 的 PyTorch 和可用的 `flock`。项目目录与运行目录分开，原始数据与处理目录放在同一文件系统，以便建立硬链接。

```bash
git clone https://github.com/YimingWangMingle/Chaozhi-Brightwise-FM.git
cd Chaozhi-Brightwise-FM
export CODE="$PWD"
export BW_ROOT="$HOME/brightwise-100m"
mkdir -p "$BW_ROOT/logs"
python3 -m venv "$BW_ROOT/venv"
export BW_PYTHON="$BW_ROOT/venv/bin/python"
"$BW_PYTHON" -m pip install -r "$CODE/requirements.txt"
cd "$BW_ROOT"
"$BW_PYTHON" "$CODE/get_simons.py"
"$BW_PYTHON" "$CODE/get_uci.py"
"$BW_PYTHON" "$CODE/brightwise/prepare.py"
"$BW_PYTHON" "$CODE/brightwise/prepare.py" --check
```

用下面的短测验证必要路径。临时目录必须为空，短测输出无法通过正式发布检查。复测可以设置新的 `BW_SMOKE_DIR`。首次实测见[运行前检查记录](docs/preflight.md)。

```bash
bash "$CODE/smoke.sh" all
bash "$CODE/smoke.sh" recovery
```

正式训练在同一运行目录中启动。默认启用 GPU 0，日志每 10 步记录一次，检查点每 250 步和每段结束时保存一次。单个训练器报错后最多重试两次。如果整台机器重启，恢复环境变量后再次运行启动命令即可从现有检查点继续。不要修改已启动阶段的 YAML 文件。

```bash
nohup setsid bash "$CODE/train.sh" >>logs/train.log 2>&1 </dev/null &
"$BW_PYTHON" "$CODE/brightwise/status.py"
tail -n 10 logs/train.log
```

`runs/status.json` 记录当前阶段，`runs/stage*/try-*/training.jsonl` 记录训练曲线。状态命令的剩余时间只使用当前段最近 100 步的速度，跨阶段的训练速度会变化。检查点恢复会保留已完成的更新数，随机采样轨迹不保证逐位相同。

## 验收和发布

正式流程自动检查五段终点、配置哈希、混合权重来源和导出的一致性。重新加载权重后，检查参数量、有限值以及预测形状。默认要求四份留出数据相对 MAE 的算术平均值小于 1。每份数据单独用模型中位数预测的平均绝对误差，除以重复最后观测值的平均绝对误差。每份权重相同。额外记录分位数损失和 10% 至 90% 区间覆盖率。

| 数据 | 每个窗口输入 → 预测步数 | 单通道窗口数 |
|---|---:|---:|
| 家庭电器 | 2,016 → 144 | 14 |
| 城市三个区域负荷 | 2,016 → 144 | 42 |
| 液压设备七路传感器 | 4,096 → 128 | 1,547 |
| 两组气体实验各十六路传感器 | 4,096 → 96 | 320 |

共 1,923 个单通道预测窗口。这是同源留出验收，不能据此推断新设备、全新领域的效果或公开榜单排名。正式报告位于 `artifacts/BrightWise-100M/evaluation.json`。默认运行到验收为止。不要在训练机上存放用于公开发布的个人凭据。

在受信任的发布机器上取得已验收的整个模型目录并切换至代码目录。仅使用官方登录命令输入令牌。以下发布步骤会在当前个人账号创建公开的 `BrightWise-100M` 仓库，拒绝覆盖已有模型。上传文件仅包括权重、配置、报告、数据清单、模型卡和许可说明。

```bash
python -m unittest discover -s tests
python brightwise/publish.py /path/to/BrightWise-100M --check
hf auth login
hf auth whoami
python brightwise/publish.py /path/to/BrightWise-100M
```

## 加载已导出的模型

从代码仓库根目录执行 `export PYTHONPATH="$PWD/vendor/simons/src"`，然后使用本地已验收目录或发布后的仓库标识。

```python
import torch
from simons import Simons

model = Simons.from_pretrained("/path/to/BrightWise-100M", device="cpu")
history = torch.sin(torch.arange(2048)[None, :] * (2 * torch.pi / 144))
forecast = model.forecast(history, horizon=96)
assert forecast.shape == (1, 96, 9)
median = forecast[0, :, 4]
print(median[:5])
```
