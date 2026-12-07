# 投影注意力深度实验：新数据结果

数据：**Train 758 / Validation 28 / Test 30**（`train_sample_splitted`，seed 42，数据指纹 `5072a0f253833527`）。
模型：`ProjectionAttention(space="compact")`；GPU 批处理训练（`--device cuda --batched --batch-size 8`），两阶段训练，AdamW，梯度裁剪 1。
以下指标均由 `stage2_best.pt` 在同一测试集上评估得到；比例 MAE 单位为百分点（pp），越低越好。

## 结果对比

| (encoder, bulk) | 最佳验证 loss（epoch） | 测试 loss | 比例 MAE (pp) | 表达 RMSE | 第二阶段轮数 | 第二阶段耗时 |
|---|---:|---:|---:|---:|---:|---:|
| (1, 0) | 0.009924（1005） | 0.064694 | 1.1877 | 1.3754 | 1031 | 0.60 h |
| (1, 1) | 0.009783（1534） | 0.064085 | 1.2691 | 1.3750 | 1588 | 1.02 h |
| **(2, 0)** | **0.009106（694）** | 0.056659 | **1.1811** | 1.3735 | 749 | **0.51 h** |
| (2, 1) | 0.009110（690） | **0.056647** | 1.2724 | **1.3734** | 690 | **0.50 h** |

## 逐批对比（30 个测试批次）

| 对比 | 比例 MAE 均值 | 胜出批次 | 均值差 |
|---|---:|---:|---:|
| (2,0) vs (1,0) | 1.1796 vs 1.1872 | (2,0) 21/30 | −0.008 pp |
| (2,1) vs (1,1) | 1.2699 vs 1.2702 | (2,1) 21/30 | 基本持平 |
| **(2,0) vs (2,1)** | **1.1796 vs 1.2699** | **(2,0) 26/30** | **−0.090 pp** |
| **(1,0) vs (1,1)** | **1.1872 vs 1.2702** | **(1,0) 24/30** | **−0.083 pp** |

## 结论

- **`(2,0)` 是四组里最值得选的配置**：比例 MAE 最低（1.1811），测试 loss 与 `(2,1)` 几乎持平，表达 RMSE 基本一样，但模型更简单、训练更快。
- **Encoder 从 1 层加到 2 层有明显收益**：验证 loss 约 0.0099 → 0.0091，测试 loss 0.0647 → 0.0567；比例 MAE 也有小幅但稳定的改善（21/30 批次）。
- **Decoder 的 bulk 自注意力在新数据上没有帮助，反而拖累比例**：无论 Encoder 是 1 层还是 2 层，`bulk=0` 都更好（24/30 和 26/30 批次，比例 MAE 低约 0.08–0.09 pp）。
- 四组的表达 RMSE 都在 1.373–1.375 之间，差异很小，不要过度解读。
- 测试集只有 30 个批次、跨供体只有 1 个批次；以上是初步结论，正式报告建议补逐场景统计或 bootstrap。

## 最佳权重

每个目录都带 `run_config.json`，可以直接用 `run_local.load_local_model(...)` 加载：

```python
from run_local import load_local_model
model = load_local_model("results/newdata/checkpoints/compact_enc2_bulk0/stage2_best.pt")
```

| 配置 | 文件 | 大小 |
|---|---|---:|
| (1, 0) | `checkpoints/compact_enc1_bulk0/stage2_best.pt` | 7.4 MB |
| (1, 1) | `checkpoints/compact_enc1_bulk1/stage2_best.pt` | 15 MB |
| (2, 0) | `checkpoints/compact_enc2_bulk0/stage2_best.pt` | 15 MB |
| (2, 1) | `checkpoints/compact_enc2_bulk1/stage2_best.pt` | 22 MB |

`stage2_latest.pt`（含优化器状态，用于续训）仍留在本地 `local_runs/newdata/`，没有提交。

## 复现命令

```powershell
cd code\projection_attention
python run_suite.py --tag newdata --device cuda --batch-size 8
```

旧数据（Train 324）的结果保留在 `Shi` 分支；本目录只包含新数据结果，不要混用。
