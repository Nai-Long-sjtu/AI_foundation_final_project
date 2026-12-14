# 项目交接说明（2026-12-12）

## 一句话

课程设计目前有一版可复现的**单头正交化/投影注意力反卷积**训练管线，并在更新后的数据上完成了「注意力深度」四组实验和「表达谱权重 λ」两组实验。当前推荐配置是 **encoder=2、bulk=0、λ=0.01**；最近一次实际跑通的是 **encoder=1、bulk=0、λ=0.1**（负结果）。

## 当前进度与分支

- 分支 **`Shi_GPU`**：已推送 `origin/Shi_GPU`，HEAD `f4dfb5b`。工作区干净，只有两个未跟踪的本地参考文件（见第 6 节）。
- **`Shi`**：只保留旧数据（Train 324）的 CPU 结果和权重。
- **`main`**：更新后的数据（Train 758）以及新的 n 维投影基座（`05a366e`/`bd7017e`）。

数据（`train_sample_splitted`）：**Train 758 / Validation 28 / Test 30**，`seed=42`，数据指纹 `5072a0f253833527`。我审计过全部 816 个样本：truth pairing 均为完整一对一，K 在 3–10。详见 `train_sample_splitted/split_summary.json`。

## 最近实际跑通的实验

**λ=0.1，encoder=1、bulk=0**，2026-12-12 00:22 完成，第二阶段 725 轮。λ=0.05 同配置也在 2026-12-11 23:52 完成。

两者都是负结果：相对 λ=0.01 基线，比例变差、表达谱只改善约 0.2%。详见 `code/projection_attention/RESULTS.md` 的“λ（表达谱权重）变体”。

## 为什么是当前方案

【观察】新数据四组深度实验的结果：

| (encoder, bulk) | 比例 MAE (pp) | 表达 RMSE | 测试 loss |
|---|---:|---:|---:|
| (1, 0) | 1.1877 | 1.3754 | 0.06469 |
| (1, 1) | 1.2691 | 1.3750 | 0.06408 |
| **(2, 0)** | **1.1811** | 1.3735 | 0.05666 |
| (2, 1) | 1.2724 | 1.3734 | 0.05665 |

- Encoder 2 层在验证/测试联合 loss 上明显优于 1 层，比例 MAE 也有小幅、稳定的改善（逐批 21/30）。
- bulk 自注意力在两种 Encoder 深度下都让比例变差（bulk=0 逐批 24/30、26/30 胜出），表达谱没有实质收益。
- 因此当前推荐 **`(2,0)` + λ=0.01**：比例最好、测试 loss 与 `(2,1)` 基本持平，模型更简单、更快。

【推测】bulk 自注意力可能在这份数据上过拟合或引入批内噪声；这是解释，不是已证实的结论。

## 负结果 / 坑

- `(1,1)`、`(2,1)` 的 bulk 自注意力没有收益，反而拖累比例；见上表。
- λ=0.05/0.1 不划算：比例 MAE 比 0.01 差 0.013–0.016 pp，逐批只赢 4–7/30；表达 RMSE 仅好约 0.2%，逐批 17/30，接近噪声。
- GPU **逐样本**训练没有明显加速（旧数据实测约 19 s/轮；CPU 正常约 10 s/轮、降速时约 37 s/轮）；真正有效的是**按 K 分组的 GPU 批处理**（旧数据 `(2,1)` 第二阶段平均约 2.1 s/轮）。
- `code/Transformer/run_local.py` 是队友原始参考文件，**原地不可运行**（它从基座 `model.py` 导入 `ProjectionAttention`，而基座没有该类）；请用 `code/projection_attention/run_local.py`。
- 批处理目前只支持 `--space compact`；`wide` 未实现批量路径。
- 旧数据结果不能在 `Shi_GPU` 上与当前结果混用；旧数据结果只在 `Shi` 分支。
- 所有结果都是 **seed 42、单次运行**；测试集 30 个批次、跨供体仅 1 个批次，尚无 bootstrap/逐场景统计，结论是初步的。

## 下一步最该验证

1. **复现 `(2,0)` 的第二种子**，并对 `(2,0)` vs `(1,0)`、`(2,0)` vs `(2,1)` 做逐场景/ bootstrap 统计；当前“encoder 2 更好、bulk 无用”只基于一次运行。
2. **在 `(2,0)` 上补 λ=0.05/0.1**；现有 λ 实验只在 `(1,0)` 上做，不能假设 λ 的权衡在最佳深度上不变。
3. 若需要对外报告，补充缺失参考/跨供体场景的分项指标；不要只看总体 30 批均值。

以上是建议，不是已完成的工作。

## 文件位置

### 代码

- `code/projection_attention/`：当前实验代码
  - `model.py`：`ProjectionAttention`、批量前向
  - `train.py`：数据读取、NNLS、两阶段训练、批量训练
  - `run_local.py`：单组入口（`--device`、`--batched`、`--expression-weight`）
  - `run_suite.py`：四组深度实验
  - `run_lambda_suite.py`：λ=0.05/0.1 两组
  - `README.md`：运行说明
  - `RESULTS.md`：新数据四组深度 + λ 的对比和结论
- `code/Transformer/`：基座
  - `model.py`：当前 n 维投影基座（main 更新后），被 `projection_attention/model.py` import
  - `README.md`：基座说明
  - `训练复现记录.md`：队友的复现记录（**未跟踪，仅本机**）
  - `run_local.py`：队友原始参考（**未跟踪，仅本机，不可原地运行**）
- `docs/interfaces.md`：数据格式与模块接口契约。

### 数据

- `train_sample_splitted/`：**当前训练数据**，Train 758 / Validation 28 / Test 30。
- `train_sample/`：旧的数据生成/原始样本目录，当前训练不使用。
- `train_sample_splitted/split_summary.json`：划分摘要；`cross_split_batches_catalogued_only: 83`。

### 权重与结果

- 四组深度最佳权重：
  `code/projection_attention/results/newdata/checkpoints/compact_enc{1,2}_bulk{0,1}/stage2_best.pt`
  （每个目录带 `run_config.json`）
- λ 最佳权重：
  `code/projection_attention/results/lambda/checkpoints/compact_enc1_bulk0_lam{0.05,0.1}/stage2_best.pt`
  λ=0.01 基线复用 `results/newdata/checkpoints/compact_enc1_bulk0/stage2_best.pt`
- 指标与曲线：
  `code/projection_attention/results/newdata/summary_*.json`、`history_*.json`
  `code/projection_attention/results/lambda/summary_*.json`、`history_*.json`
- 原始运行目录：`code/projection_attention/local_runs/newdata/`、`local_runs/lambda/`（**仅本机，gitignored**；含 `stage2_latest.pt` 和日志）。
- 旧数据结果/权重：只在 `Shi` 分支的 `code/projection_attention/results/checkpoints/`；`Shi_GPU` 上已移除。

### 仅本机、未提交的文件

- `local_runs/**`：所有原始训练目录、`stage2_latest.pt`、日志。
  - `local_runs/newdata/`、`local_runs/lambda/`：当前新数据运行。
  - `local_runs/compact_*`：旧数据（Train 324）的本地运行目录，仅本机；不要和新数据结果混用。
- `code/Transformer/run_local.py`（不可原地运行）。
- `code/Transformer/训练复现记录.md`（队友记录）。
- `.archify/`、`.playwright-mcp/`（本地图表/浏览器检查产物，已 gitignore）。

## 复现命令

```powershell
cd code\projection_attention

# 四组深度（新数据，GPU 批处理）
python run_suite.py --tag newdata --device cuda --batch-size 8

# λ=0.05 / 0.1
python run_lambda_suite.py --tag lambda --device cuda --batch-size 8

# 单组冒烟
python run_local.py --smoke --device cuda --batched --batch-size 2 --encoder-layers 1 --bulk-layers 0
```

## 观察 vs 推测

- **实际观察**：上表指标、逐批胜负、训练耗时、批量 vs 逐样本前向的最大差异约 1e-6、数据审计结果。
- **推测**：bulk 自注意力为何有害、λ 增大为何收益很小；这些没有额外实验证实。
- 不要把第 3 节“推荐 (2,0)”写成统计显著结论；它只是一次 seed 42 运行中测试集表现最好的配置。
