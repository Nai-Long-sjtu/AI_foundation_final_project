# 数据格式与模块接口契约

> 并行开发前请先读这一份。**模块之间只依赖这里写明的文件和函数签名**，
> 任何格式变更都必须先改本文档并在 PR 中说明，避免最后的合并冲突。

---

## 1. 全局约定

| 常量 | 值 | 含义 |
|---|---|---|
| `SEED` | `42` | 所有随机采样的固定种子 |
| `TARGET_SUM` | `10_000` | 每个细胞归一化后的总表达量 |
| `UNITS` | `100_000` | 导出时的小数放大倍数（5 位小数） |
| `MARKER_COUNT` | `800` | 每个样本选出的 marker 基因上限 |

通用规则：

- 所有矩阵值必须**有限且非负**。
- 基因 ID、细胞 barcode 在各自表内必须**唯一**。
- 表达矩阵的**列顺序**必须与标签文件的**行顺序**严格一致。
- 文本表统一 UTF-8（允许 BOM），`\t` 分隔，`\n` 换行，数值用 `%.12g`。

---

## 2. 单样本目录

```
<root>/<tissue>/<donor>/
├── singleCellExpr.txt
├── singleCellLabels.txt
├── markers.txt
├── sigGenes.txt
├── cellTypeExpr.txt
└── signature.txt
```

### 2.1 `singleCellExpr.txt` — 基因 × 细胞

- 第一行：列名，即细胞 barcode；首字段可省略，或为 `gene` / `gene_id`（读取时会自动丢弃）。
- 之后每行：`gene<TAB>count<TAB>count...`。
- 每个细胞的计数之和归一化为 `TARGET_SUM`（含 5 位小数的定点表示）。
- 这是所有下游读取的核心文件，**不要改变列顺序或每列总和**。

### 2.2 `singleCellLabels.txt` — 细胞类型标签

```text
value
fibroblast
macrophage
...
```

- 必须是单列，表头为 `value`；行数与表达矩阵列数一致。

### 2.3 `markers.txt` — 细胞类型 marker

```text
cell_type	gene
fibroblast	COL1A1
...
```

- 每个细胞类型至少 1 个 marker；基因可跨类型重复，但 `(cell_type, gene)` 唯一。

### 2.4 `sigGenes.txt` — marker 基因清单

```text
value
COL1A1
...
```

### 2.5 `cellTypeExpr.txt` — 参考表达谱

- 基因 × 细胞类型；第一列是基因（index），列名是细胞类型。
- **每一列之和 = `TARGET_SUM`**。

### 2.6 `signature.txt`

- `cellTypeExpr.txt` 中 marker 基因对应行的子集，格式相同。

---

## 3. 合并后的样本目录

`combine_celltype.py` 输出 `combined_CELLxGENE/<tissue>/<donor>/`，文件名与第 2 节完全一致：

- `singleCellExpr.txt`：原样复制。
- `singleCellLabels.txt`：按合并规则改写。
- `cellTypeExpr.txt` / `signature.txt` / `markers.txt` / `sigGenes.txt`：重新计算。
- 合并后 `cellTypeExpr.txt` 每列之和仍为 `TARGET_SUM`（脚本内有断言）。

---

## 4. 伪 bulk 文件

### 4.1 `bulk.txt` — 基因 × mixture

- 第一列表头为 `gene`，之后是 `Mixture1..N`。
- 值是"按细胞比例加权的平均表达"，位于 `TARGET_SUM` 归一化尺度上。

### 4.2 `bulkRatio.txt` — 细胞类型 × mixture

- 第一列表头为 `cell_type`，之后是 `Mixture1..N`。
- **每一列（每个 mixture）比例之和 = 1**。

### 4.3 `plan.json`（staging 目录）

`generate_singleCell_marker_umap.py --plan` 写出，包含：

```json
{
  "dropped_before_filter": 0,
  "source": "...h5ad",
  "genes": 0,
  "samples": [{"tissue": "", "donor": "", "before": 0, "cells": 0, "types": 0, "nnz": 0}]
}
```

---

## 5. NMF 输出

| 文件 | 维度 | 约定 |
|---|---|---|
| `componentRatio.txt` | component × sample | 每列（每个样本）之和 = 1 |
| `componentExpr.txt` | gene × component | 非负表达谱 |

---

## 6. 模块职责与公共接口

### `bulk_generation/single_cell.py`（共享，改动需 review）

| 函数 | 契约 |
|---|---|
| `read_counts(line, buffer, row_number)` | 解析一行 TSV 到 `buffer`；失败抛 `ValueError` |
| `read_labels(path) -> np.ndarray[object]` | 校验 `value` 表头 |
| `read_marker_genes(path) -> set[str]` | 支持 `gene` 或 `value` 列 |
| `select_variable_genes(means, variances, limit)` | Seurat 式方差稳定化排序 |
| `load_expression(path, n_labels, gene_limit)` | 返回 `(cells × genes 的 float32 矩阵, keep mask)` |
| `run_pca(expression)` | 返回 `(coordinates, explained_variance_ratio)` |
| `embed_and_cluster(coordinates, resolution)` | 返回 `AnnData`（含 `X_pca` / `X_umap` / `leiden`） |
| `save_figure(...)` | 写三面板 UMAP/PCA 图 |

### `bulk_generation/generate_bulk.py`

- `sample_mixtures(type_indices, n_bulks, target, seed)`：Dirichlet 比例采样，返回 `(sampling, proportions)`。
- `aggregate_expression(...)`：分块读取并聚合，返回 `(genes, bulk)`。
- `generate(donor_dir, cell_types=None, output_dir=None)`：生成 `bulk.txt` / `bulkRatio.txt`。
- `sampling_weights(...)`、`bulk_and_reference(...)`、`read_marker_inputs(...)`：
  marker-NMF 实验的拟合/参考细胞划分。
- `export_combined_experiment()`：为所有合并样本导出 bulk。

### `bulk_generation/generate_singleCell_marker_umap.py`

- `sample_plan(file)`：从 h5ad 生成样本计划 `(samples, raw_ptr, dropped)`。
- `load_counts(...)`、`gene_stats(...)`：分块归一化与按类型统计。
- `select_markers(profiles)`：最多 800 个、跨类型均衡的 marker。
- `write_expression(...)`：写出 `singleCellExpr.txt`。

### `NMF/nmf.py`

| 函数 | 契约 |
|---|---|
| `fit_components(matrix, n_components)` | 返回 `(proportions [sample × component], profiles [gene × component])` |
| `estimate_rank(matrix)` | SVD 相对奇异值选秩 |
| `select_reference_rank(bulk, reference, ...)` | 参考证据选秩 |
| `decompose(input_path, output_path, marker_genes=None, *, reference=None)` | 写 `componentRatio.txt` / `componentExpr.txt` |

### `NMF/pair_celltype.py`

- `pair_rmse(matrix)`：返回 `[(row, col, is_dual_min)]`，一对一行/列最小值配对。
- `order_for_display(record, pairs)`：把配对放到对角线。

### `deconvolution/`

| 符号 | 契约 |
|---|---|
| `prepare_sample(donor)` | 返回 `bulk/truth/reference/names/genes/mixtures/marker/variance/proportions/profiles` |
| `Settings` | 参考惩罚、近端惩罚、迭代与收敛阈值 |
| `solve(bulk, profiles, proportions, reference, pairs, gene_weights, settings)` | 返回 `Estimate(profiles, proportions, iterations, converged, relative_reconstruction_error)` |

---

## 7. 待办：路径配置化

目前输入/输出路径散落在各脚本顶部（`INPUT_ROOT`、`DONOR_DIR`、`BULK_INPUT_FILES` 等），
每人机器路径不同，是并行开发的主要冲突源。计划统一为：

- `configs/example.yaml`（提交）定义键名与默认值；
- `configs/local.yaml`（gitignore）保存个人路径；
- 脚本通过 `code/common/config.py` 读取，并允许 CLI 参数覆盖。

在此之前，**不要提交个人的本地路径修改**；需要改路径时在 PR 里说明。
