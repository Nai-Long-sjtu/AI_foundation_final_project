# 投影注意力深度实验：本地结果

> **注意：本页结果基于旧数据（Train 324 / Validation 28 / Test 30）。**
> `main` 已更新为 Train 758 / Validation 28 / Test 30，所有模型需要按 `README.md` 的
> “更新数据后的四组任务”重新训练；新结果请放在新的 `local_runs/newdata/` 下，不要和本页混用。

数据划分：Train 324 / Validation 28 / Test 30（`train_sample_splitted`，seed 42）。
模型：`ProjectionAttention(space="compact")`，两阶段训练，AdamW，梯度累积 4，梯度裁剪 1。
以下指标均由 `stage2_best.pt` 在同一测试集上评估得到；比例 MAE 单位为百分点（pp），越低越好。这些结果是 CPU 训练得到的；GPU 重跑可能因浮点差异有极小不同。

## 结果对比

| 变体 (encoder, bulk) | 最佳验证 loss（epoch） | 测试 loss | 比例 MAE (pp) | 表达 RMSE |
|---|---:|---:|---:|---:|
| **(2, 1)** | **0.009388**（762） | **0.06031** | **1.179** | 1.372 |
| (1, 2) | 0.010114（1654） | 0.06387 | 1.514 | **1.365** |
| (1, 1)* | 0.010042（1646） | 0.06373 | 1.258 | 1.366 |

\* `(1,1)` 来自队友 `训练复现记录.md` 中的 compact 结果，不是本次本地运行，但使用同一数据划分和评估口径。

## 逐批对比（30 个测试批次）

- 比例 MAE：`(2,1)` 在 **29/30** 个批次上优于 `(1,2)`，平均低 **0.335 pp**；唯一例外是 T013（`(1,2)` 低约 0.016 pp）。
- 表达 RMSE：两者基本持平（1.372 vs 1.365，差异在 0.5% 以内，视为噪声）。
- 测试联合 loss：`(2,1)` 更低。

## 初步结论

- 在你负责的两个变体中，**`(2,1)` 明显优于 `(1,2)`**。
- 相对 `(1,1)`：多一层 Encoder 改善了比例（1.258 → 1.179），多一层 bulk 自注意力反而变差（1.258 → 1.514）。
- 这只是 2×2 网格的一半；需要 `(1,0)` 和 `(2,2)` 才能判断完整趋势和交互效应。

## 注意事项

- 测试集只有 30 个批次，跨供体只有 1 个批次；整体均值容易被少数批次影响，建议后续补逐场景统计或 bootstrap。
- `(1,2)` 训练到 1700 轮，`(2,1)` 只到 816 轮；`(1,2)` 训练更久却更差，不是训练不足造成的。
- 这里的 `(1,1)` 和 README 中的基座不是同一个架构，不能直接把 1.041 pp 拿来比较。
- `local_runs/*_smoke` 只用于验证链路，样本数 2–4，不能当结论。

## 复现命令

```powershell
cd code\projection_attention
python run_local.py --encoder-layers 1 --bulk-layers 2 --threads 3
python run_local.py --encoder-layers 2 --bulk-layers 1 --threads 3
```

原始产物在 `local_runs/`（已被 `.gitignore` 排除）。最佳权重已复制到 `results/checkpoints/`，可直接下载用于评估：

| 文件 | 大小 |
|---|---:|
| `checkpoints/compact_enc1_bulk2/stage2_best.pt` | 22 MB |
| `checkpoints/compact_enc2_bulk1/stage2_best.pt` | 22 MB |

每个检查点目录同时带 `run_config.json`，因此可以直接用 `run_local.load_local_model(...)` 加载：
`load_local_model("results/checkpoints/compact_enc1_bulk2/stage2_best.pt")`。

`stage2_latest.pt`（约 67 MB，含优化器状态，用于断点续训）仍留在本地 `local_runs/`，没有提交；需要续训或完整恢复点的话再单独共享。
