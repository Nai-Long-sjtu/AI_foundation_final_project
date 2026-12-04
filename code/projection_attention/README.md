# 投影注意力深度实验（本地复现）

本目录把 `code/Transformer/训练复现记录.md` 里的训练代码整理成可直接运行的三个文件，用于本地验证 `(encoder 自注意力层数, decoder bulk 自注意力层数)` 的变体。

| 文件 | 作用 |
|---|---|
| `model.py` | `ProjectionAttention` 及其投影模块；从 `code/Transformer/model.py` 加载基础模型与工具函数 |
| `train.py` | 数据读取、NNLS 目标、两阶段训练、验证与检查点 |
| `run_local.py` | 命令行入口：指定深度、线程、数据路径和输出目录 |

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
- `local_runs\compact_enc1_bulk2_smoke\status.json` 里 `state` 为 `complete`；
- 同目录下生成 `summary.json`、`stage1_best.pt`、`stage2_best.pt`。

## 正式训练

```powershell
python run_local.py --encoder-layers 1 --bulk-layers 2 --threads 3
python run_local.py --encoder-layers 2 --bulk-layers 1 --threads 3
```

输出默认在 `local_runs\compact_enc1_bulk2\` 和 `local_runs\compact_enc2_bulk1\`。完整训练按记录里的平台期策略运行（第一阶段至少 100 轮，第二阶段至少 160 轮），CPU 上可能需要数小时。

## 参数

| 参数 | 含义 |
|---|---|
| `--encoder-layers` | Encoder 自注意力层数，至少 1 |
| `--bulk-layers` | Decoder bulk 自注意力层数，0 表示关闭 |
| `--space` | `compact`（n 维投影）或 `wide`（800 维直接投影），默认 `compact` |
| `--threads` | CPU 线程数，默认 3 |
| `--data` | 数据根目录，默认仓库根的 `train_sample_splitted` |
| `--output` | 输出目录；默认按模型配置命名 |
| `--smoke` | 冒烟测试：小样本、每阶段 1 轮 |
| `--limit` | 每个 split 最多使用的样本数，0 表示全部 |

## 说明

- 训练协议、超参、数据划分和随机种子都沿用 `训练复现记录.md`：seed 42，AdamW，梯度累积 4，梯度裁剪 1，第二阶段基因重排 + 组分重排。
- 同一个输出目录只能对应同一份 `run_config.json`；换参数或重跑冒烟测试时，请换一个输出目录，或先删除旧目录。
- 当前脚本按记录在 CPU 上运行；如果后续要上 GPU，需要把模型和数据显式搬到 `cuda`，并检查 `torch.Generator` 的设备一致性。
