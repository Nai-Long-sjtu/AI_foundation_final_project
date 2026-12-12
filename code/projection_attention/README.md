# 投影注意力深度实验（本地复现）

本目录把 `code/Transformer/训练复现记录.md` 里的训练代码整理成可直接运行的三个文件，用于本地验证 `(encoder 自注意力层数, decoder bulk 自注意力层数)` 的变体。

| 文件 | 作用 |
|---|---|
| `model.py` | `ProjectionAttention` 及其投影模块；从 `code/Transformer/model.py` 加载基础模型与工具函数 |
| `train.py` | 数据读取、NNLS 目标、两阶段训练、验证与检查点 |
| `run_local.py` | 命令行入口：指定深度、线程、数据路径、lambda 和输出目录 |
| `run_suite.py` | 顺序运行 `(1,0)`、`(1,1)`、`(2,0)`、`(2,1)` 四组 GPU 批处理任务 |
| `run_lambda_suite.py` | 在 `(1,0)` 上运行 lambda=0.05 / 0.1 两组 GPU 批处理任务 |

## 环境

使用 `ai_final` 环境（Python 3.11，PyTorch 2.x，NumPy / SciPy / pandas）。在仓库根目录下运行：

```powershell
cd code\projection_attention
```

## 先跑冒烟测试（今天验证用）

冒烟测试每个 split 只取 4 个样本，两个阶段各训 1 轮，用来确认整条链路能跑通：

```powershell
python run_local.py --smoke --encoder-layers 1 --bulk-layers 2 --threads 3
python run_local.py --smoke --encoder-layers 2 --bulk-layers 1 --threads 3
```

成功标志：

- 终端最后打印 `SMOKE OK`；
- `local_runs\compact_enc1_bulk2_smoke\status.json`（GPU 冒烟是 `..._smoke_gpu\`）里 `state` 为 `complete`；
- 同目录下生成 `summary.json`、`stage1_best.pt`、`stage2_best.pt`。

## 正式训练

```powershell
python run_local.py --encoder-layers 1 --bulk-layers 2 --threads 3
python run_local.py --encoder-layers 2 --bulk-layers 1 --threads 3
```

CPU 运行输出默认在 `local_runs\compact_enc1_bulk2\` 和 `local_runs\compact_enc2_bulk1\`；GPU 运行会带 `_gpu` 后缀。完整训练按记录里的平台期策略运行（第一阶段至少 100 轮，第二阶段至少 160 轮），CPU 上可能需要数小时；GPU 的耗时取决于逐样本循环和显卡占用。

## 用 GPU 训练

当前环境里的 PyTorch 已经是 CUDA 版本（`torch 2.11.0+cu128`，RTX 5070 可用），**不需要另外安装 CUDA**。脚本已经支持把模型和数据搬到 GPU：

```powershell
# 先用小样本确认 GPU 链路
python run_local.py --smoke --device cuda --encoder-layers 1 --bulk-layers 2

# 正式训练（默认 --device auto 会自动选 CUDA）
python run_local.py --device cuda --encoder-layers 1 --bulk-layers 2 --threads 3
python run_local.py --device cuda --encoder-layers 2 --bulk-layers 1 --threads 3
```

注意：

- `--device auto`（默认）会在 CUDA 可用时自动用 GPU；想强制 CPU 就加 `--device cpu`。
- GPU 运行的默认输出目录会多一个 `_gpu` 后缀，例如 `local_runs\compact_enc1_bulk2_gpu`，不会覆盖之前的 CPU 结果。
- 想接着已有的 CPU 运行继续训练，可以显式指定原输出目录，例如  
  `python run_local.py --device cuda --output local_runs\compact_enc1_bulk2 ...`；检查点本身与设备无关，`torch.load` 会按 `map_location` 转换。
- GPU 和 CPU 的浮点结果可能有极小差异；做深度对比时，四组变体最好统一用同一种设备。
- 查看 GPU 占用：另开终端运行 `nvidia-smi`。如果显存不足（本模型和数据合计远小于 8 GB，一般不会），先关掉其他占用显存的程序。

## 批处理（真正利用 GPU）

`--batched` 会把相同 K 的样本拼成 `[B,100,800]` 的 batch，走批量前向；这是目前 GPU 上真正提速的方案（仅支持 `--space compact`）。

```powershell
# 冒烟
python run_local.py --smoke --device cuda --batched --batch-size 2 --encoder-layers 1 --bulk-layers 2

# 正式训练
python run_local.py --device cuda --batched --batch-size 8 --encoder-layers 1 --bulk-layers 2 --threads 3
python run_local.py --device cuda --batched --batch-size 8 --encoder-layers 2 --bulk-layers 1 --threads 3
```

输出目录会带 `_gpu_batched`，例如 `local_runs\compact_enc1_bulk2_gpu_batched\`。

RTX 5070 上实测（324 个训练样本 + 28 个验证样本，单轮第二阶段）：

| 方案 | 单轮耗时 |
|---|---:|
| 逐样本 CPU（正常） | 约 10 秒 |
| 逐样本 CPU（降速时） | 约 37 秒 |
| 逐样本 GPU | 约 19 秒 |
| **批处理 GPU（batch 8）** | **约 3.8 秒** |

注意：

- 批处理把有效 batch 从“逐样本累积 4”改成了 `--batch-size`；比较不同变体时请使用相同的 batch size。
- 批量前向与逐样本前向做过等价测试，同一样本的最大差异约 `1e-6`；但训练时随机数序列不同，最终结果不会与逐样本训练完全一致。
- 显存不足时降低 `--batch-size`；8 GB 下 batch 8 和 batch 16 都远不会占满。
- 验证和测试仍按逐样本评估，指标口径不变。

## 更新数据后的四组任务

`main` 更新后的数据是 **Train 758 / Validation 28 / Test 30**（旧数据是 324 / 28 / 30）。旧 `local_runs\compact_*` 都是旧数据训练出来的，不要和新结果混在一起。

`run_suite.py` 会按顺序运行你的四组配置：

```powershell
# 先看命令，不实际训练
python run_suite.py --tag newdata --device cuda --batch-size 8 --dry-run

# 正式跑四组
python run_suite.py --tag newdata --device cuda --batch-size 8
```

- 输出：`local_runs\newdata\compact_enc{encoder}_bulk{bulk}_gpu_batched\`
- 日志：`local_runs\newdata\logs\enc{encoder}_bulk{bulk}.log`
- 已完成的组会自动跳过；中断的组用同一命令重跑会从 `stage2_latest.pt` 继续。
- 每组使用 `--device cuda --batched --batch-size 8`。
- 结束时脚本会打印四组的 `best_epoch / test_loss / proportion_mae_pp / expression_rmse` 汇总表。
- 每组开始时会打印数据指纹（`run_config.json` 里也会保存）；如果数据再变，旧输出目录会因为指纹不一致而拒绝续跑，需要换 `--tag`。
- 本次四组的结果、逐轮曲线和最佳权重已整理到 `results/newdata/`，详见 `RESULTS.md`；旧数据结果只在 `Shi` 分支保留。

四组是顺序运行的；如果只想跑其中几组：

```powershell
python run_suite.py --tag newdata --only 1,0 2,0
```

## lambda（表达谱权重）变体

在 `(encoder=1, bulk=0)` 的基础上，把第二阶段的表达谱 MSE 权重从默认 0.01 分别改成 **0.05** 和 **0.1**；其他设置不变。

```powershell
# 先看命令
python run_lambda_suite.py --tag lambda --device cuda --batch-size 8 --dry-run

# 正式跑两组
python run_lambda_suite.py --tag lambda --device cuda --batch-size 8
```

输出：

```
local_runs\lambda\compact_enc1_bulk0_lam0.05_gpu_batched\
local_runs\lambda\compact_enc1_bulk0_lam0.1_gpu_batched\
local_runs\lambda\logs\enc1_bulk0_lam*.log
```

注意：

- lambda 只影响**第二阶段**的损失 `比例 MSE + lambda × 表达谱 MSE`；第一阶段不变。
- 不同 lambda 的 `test loss` 权重不同，**不能直接横比**；应比较 `proportion_mae_pp` 和 `expression_rmse`。
- 输出目录自带 `_lam0.05` / `_lam0.1`，不会和之前的 0.01 运行冲突。
- 两组结果、曲线和最佳权重已整理到 `results/lambda/`；对比表和结论见 `RESULTS.md` 的“λ（表达谱权重）变体”一节。

## 参数

| 参数 | 含义 |
|---|---|
| `--encoder-layers` | Encoder 自注意力层数，至少 1 |
| `--bulk-layers` | Decoder bulk 自注意力层数，0 表示关闭 |
| `--space` | `compact`（n 维投影）或 `wide`（800 维直接投影），默认 `compact` |
| `--device` | `auto`（默认，CUDA 可用时用 GPU）、`cpu` 或 `cuda` |
| `--batched` | 按 K 分组批量训练（仅 compact） |
| `--batch-size` | 批量训练时每步的样本数，默认 8 |
| `--expression-weight` | 第二阶段表达谱 MSE 权重 lambda，默认 0.01 |
| `--threads` | CPU 线程数，默认 3；GPU 训练时主要影响数据读取 |
| `--data` | 数据根目录，默认仓库根的 `train_sample_splitted` |
| `--output` | 输出目录；默认按模型配置命名 |
| `--smoke` | 冒烟测试：小样本、每阶段 1 轮 |
| `--limit` | 每个 split 最多使用的样本数，0 表示全部 |

## 说明

- 训练协议、超参、数据划分和随机种子都沿用 `训练复现记录.md`：seed 42，AdamW，梯度累积 4，梯度裁剪 1，第二阶段基因重排 + 组分重排。
- 同一个输出目录只能对应同一份 `run_config.json`；换参数或重跑冒烟测试时，请换一个输出目录，或先删除旧目录。
- 默认 `--device auto`：CUDA 可用时自动上 GPU，否则回退 CPU；GPU 运行的默认输出目录带 `_gpu` 后缀。
- GPU 训练时模型、数据、优化器和随机数生成器都会放在 CUDA 上；CPU 只负责读文件和 NNLS 预处理。
