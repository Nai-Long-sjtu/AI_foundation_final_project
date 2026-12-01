# Semi-reference Cellular Deconvolution Based on NMF and Attention

> 人工智能基础 · 期末项目
> 成员：Xiuyuan Lu、Xiang Shi、Chenyu Zhang

利用 Tabula Sapiens 单细胞数据构造带真实比例的伪 bulk 数据，先以 NMF 得到基线，
再通过参考谱锚定与注意力匹配，估计半参考场景下的细胞类型比例与表达谱。
详细任务、方法与评测计划见 [project_proposal/project_proposal.pdf](project_proposal/project_proposal.pdf)。

---

## 1. 仓库结构

```
final_project/
├── code/
│   ├── bulk_generation/   # h5ad → 单样本导出 → 合并细胞类型 → 伪 bulk → UMAP/PCA 图
│   ├── NMF/               # NMF 分解、组件与参考细胞类型的配对、RMSE 热图
│   └── deconvolution/     # 参考锚定的交替块坐标反卷积（库代码，无 CLI）
├── docs/
│   └── interfaces.md      # 数据格式与模块接口契约（并行开发必读）
├── project_proposal/      # 项目提案
├── reference/             # 参考文献 PDF
├── requirements.txt       # Python 依赖
├── .gitattributes         # 统一换行符 / 二进制标记
└── .gitignore
```

**数据不进入仓库。** 原始 h5ad、导出的表达矩阵、伪 bulk 和所有结果图都放在共享数据目录
（当前约定为 `D:\course_project\...`），仓库只保存代码、配置和文档。

---

## 2. 环境配置

参考环境：**conda `walmart-sales`（Python 3.11）**。`requirements.txt` 的版本已按该环境锁定，
并已验证 numba JIT、`scanpy` 的 `leiden(flavor="igraph")` 和 UMAP 均可运行。

```bash
conda activate walmart-sales
cd final_project
python -m pip install -r requirements.txt
```

VS Code 中选择解释器：底部右下角的 Python 版本，或 `Ctrl+Shift+P` → **Python: Select Interpreter**
→ 选 `walmart-sales`。
若 Pylance 报 `无法解析导入 numba / scanpy / anndata`，几乎都是解释器选错或依赖未装，先确认：

```bash
python -c "import numba, scanpy, anndata, h5py, umap, igraph; print('ok')"
```

> 注：安装 `scanpy` 时把 `walmart-sales` 里的 pandas 从 3.0.x 降到了 2.3.3（scanpy 的依赖约束），
> 如果该环境里还有别的项目依赖 pandas 3，请留意。

---

## 3. 流水线

所有命令都在 `code/` 目录下执行（脚本内含路径兼容逻辑，也可用 `python code/...py`）。

### 3.1 导出单样本数据

```bash
cd code
python -m bulk_generation.generate_singleCell_marker_umap <staging_dir> --plan   # 先看样本计划
python -m bulk_generation.generate_singleCell_marker_umap <staging_dir> --workers 2 --shard 0
```

每个样本输出 6 个文件（格式见 [docs/interfaces.md](docs/interfaces.md)）以及一张 UMAP/PCA 图。

### 3.2 合并细胞类型

```bash
python -m bulk_generation.combine_celltype \
  --source <CELLxGENE_root> --rules <combine_all.txt> --output <combined_CELLxGENE>
```

### 3.3 绘制合并后的 UMAP / PCA

```bash
python -m bulk_generation.generate_umap --workers 2 --shard 0
python -m bulk_generation.generate_umap_with_markers --workers 2 --shard 0
```

### 3.4 生成伪 bulk

```bash
python -m bulk_generation.generate_bulk                      # 单样本模式（见文件顶部配置）
python -m bulk_generation.generate_bulk --list-cell-types    # 列出可用的细胞类型
python -m bulk_generation.generate_bulk --combined-experiment # 为所有合并样本写 bulk 输入
```

### 3.5 NMF 基线与组件配对

```bash
python -m NMF.nmf                            # componentRatio.txt + componentExpr.txt
python -m NMF.generate_pairing_rmse_heatmap  # 每样本 RMSE 热图
python -m NMF.pair_celltype                  # 对 RMSE 矩阵做最优配对
```

### 3.6 参考锚定交替反卷积（库）

`deconvolution/` 下两个模块没有 `main`，作为库调用：

```python
from deconvolution.prepare_alternating_inputs import prepare_sample
from deconvolution.alternating_deconvolution import solve, Settings

data = prepare_sample(donor_dir)          # bulk / 真值 / 参考 / NMF 初值
estimate = solve(data["bulk"], data["profiles"], data["proportions"],
                 data["reference"], pairs, gene_weights, Settings())
```

---

## 4. 路径配置（当前状态）

目前各脚本的输入/输出路径是文件顶部的模块级常量，例如
`generate_umap.py` 的 `INPUT_ROOT`、`nmf.py` 的 `BULK_INPUT_FILES`。
**这些路径因机器而异，不要直接提交个人的本地修改。**

- 有 CLI 参数的脚本（`combine_celltype`、`generate_umap_with_markers` 等）优先用参数覆盖。
- 其余脚本的路径改造（统一 `configs/` + 环境变量）列在并行开发前的待办中，见
  [docs/interfaces.md](docs/interfaces.md#5-待办路径配置化)。

---

## 5. 协作规范

| 事项 | 约定 |
|---|---|
| 主分支 | `main` 受保护，禁止直接 push，必须 PR + 至少 1 人 review |
| 分支命名 | `feat/<模块>-<内容>`、`fix/<内容>`、`docs/<内容>` |
| 提交信息 | `feat: ...` / `fix: ...` / `docs: ...` / `refactor: ...` / `chore: ...` |
| 合并方式 | PR 内 squash merge，合并前先 `git pull --rebase origin main` |
| 目录归属 | `bulk_generation/`、`NMF/`、`deconvolution/` 各由一人主责 |
| 共享文件 | `single_cell.py`、`requirements.txt`、`docs/interfaces.md` 改动前先在群里说明 |
| 数据/产物 | 不提交 h5ad、大矩阵、结果图；只提交代码与文档 |

日常循环：

```bash
git switch main && git pull --rebase
git switch -c feat/nmf-attention
# ... 小步提交 ...
git push -u origin feat/nmf-attention
# 在 GitHub 开 PR → review → squash merge → 删除分支
```

### 5.1 在 VS Code 图形界面里操作（无需命令行）

1. **建分支**：点左下角状态栏的分支名（如 `Shi`）→ **创建新分支 / Create new branch** → 输入
   `feat/xxx`（从 `main` 或当前基线创建）。
2. **暂存 + 提交**：左侧 **源代码管理 / Source Control**（`Ctrl+Shift+G`）→ 鼠标悬停文件点 `+`
   暂存（或在 "更改" 标题旁一次性全部暂存）→ 消息框输入提交信息 → 点 `✓` 提交。
3. **发布分支**：状态栏点 **发布分支 / Publish Branch**（或源代码管理 `...` 菜单 → 推送）。
4. **发起 PR**：
   - 装了 **GitHub Pull Requests and Issues** 扩展：源代码管理视图顶部 **Create Pull Request**，
     或命令面板执行 `GitHub Pull Requests: Create Pull Request`，base 选 `main`，PR 模板会自动带出。
   - 没装扩展：推送后 VS Code 会弹出通知 **在 GitHub 上创建 PR**；或打开
     `github.com/Nai-Long-sjtu/AI_foundation_final_project`，点 **Compare & pull request**。
5. **日常同步**：点状态栏 **同步更改 / Sync Changes**（= pull + push）。**每次开工前先同步。**
6. **合并**：在 GitHub 网页上点 **Squash and merge** → **Delete branch**。

> 提交前扫一眼 "更改" 列表，确认没有 `.h5ad`、大矩阵、结果图被加进来。

---

## 6. 常见问题

- **`ModuleNotFoundError: numba/scanpy/anndata`**：解释器或依赖不对，见第 2 节。
- **Pylance 报 `Colormap.colors` 不存在**：matplotlib 类型桩的已知误报，运行时正常。
- **Windows 上文件换行反复变化**：确认已提交 `.gitattributes`，并执行
  `git add --renormalize .`。
- **内存不足**：脚本已按块读取；用 `--workers/--shard` 分片运行，并保持 `threadpool_limits`。
