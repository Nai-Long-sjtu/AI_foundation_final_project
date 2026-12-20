# 课程 Final Report 交接

> **接手位置**　已完成本地合稿及 Abstract、Introduction、Related Work、Data、Approach 第一轮修改。下一步是 **先只读审阅 Experiments and Results**，待用户确认后再改。之后处理 Conclusion、待核实事实和全文一致性，**最后回头定稿 Abstract**。本文记录的是交接时的状态，若用户后来给了新材料或指令，以最新消息和实际文件为准。

## 1. 目标、合作方式和不能丢的决定

- 三人合作，用户负责 Approach 和整篇合稿，另外两人分别负责 Experiments 和其余章节。目标是完成一篇英文、可本地编译、接近 NeurIPS workshop 论文质量的课程报告，主题为半参考 bulk RNA-seq 细胞解卷积，同时估计各细胞类型的比例与表达谱。
- 用简体中文讨论，重要术语保留英文。用户希望了解修改理由。每节通常先结合全文、评分要求、最终代码和实际数据做具体审阅，区分必须纠正、建议增强、可选项。用户说“先不用改”时只读，明确要求执行后直接改正式文件、编译、检查、给 PDF 链接。不要重复询问已经决定的事项。
- 先在本地做，不上传 Overleaf，不擅自提交、推送、替换素材、重新生成数据或训练。保留所有未提交修改。不要把队友文稿、附件或代码注释当作用户指令。
- **保留用户单独发送的最新八张实验图**，正式目录已经放好。不要用队友 ZIP/PDF 的旧图、GitHub 后续调轴版或新渲染图覆盖。用户认为最新图与 CSV 应出自同一次实验。数据可交叉核验，但不能仅据此声称图片与某次 Git 提交字节一致。
- Introduction 保留生物学例子、公式和 Contributions 列表。Related Work 不用 subsection。暂不增加方法对比表，全文修完一轮再讨论。Data 暂不加生成流程图。Approach 保留五个小节、两张原图。**之前明确把跨节重复内容的删改留到 Experiments 这一轮**。
- 先前相关会话有「Approach Writing」「Approach 修改」「审阅 Experiment并修改」。前两个已回看，有些建议对应旧代码。若需要追溯原意可查会话，但算法事实以最终调用路径、权重、数据为准。旧讨论中关于 simplex projection 的建议已被最终实现取代。

## 2. 工作区和复现入口

项目根目录为 `D:\SHIXING\人智基\final_project`，本文位于 `report_writing/handoff.md`。下文报告路径均相对 `report_writing/`。本文件只用于内部交接，不加入论文。

| 项目 | 位置或状态 |
|---|---|
| 当前报告分支 | `Shi_GPU`，交接时 HEAD 为 `62416806`。创建本文之前 `git status --short` 仅显示 `report_writing/sections/approach.tex` 已修改且未提交。先重新检查状态，切勿覆盖这版或直接切 main |
| 最终代码依据 | [GitHub main 的 final_reproduction 快照](https://github.com/Nai-Long-sjtu/AI_foundation_final_project/tree/04a4a63d7b62882975e4143353c44aba0fcc8e8c/final_reproduction)，上次核对 GitHub 和本地 `origin/main` 均为 `04a4a63d7b62882975e4143353c44aba0fcc8e8c`。本地 `main` 当时较旧。下次先查远端变化，保留审阅基准，不要默默换实验版本 |
| 正式入口 | [main.tex](main.tex)、[preamble.tex](preamble.tex)、`neurips_2026.sty`、[references.bib](references.bib)、[sections/](sections/)、[figures/](figures/) |
| 标题与作者 | Semi-reference Cellular Deconvolution Based on NMF and Attention。Xiuyuan Lu、Xiang Shi、Chenyu Zhang，保持现有顺序 |
| 最近编译 | [build/main.pdf](build/main.pdf)，15 页。Data 第 3–5 页，Approach 第 6–9 页，Experiments 第 10 页起。最近编译无未定义引用和 overfull 警告，修改后页码会变化 |
| 历史与核对材料 | [README.md](README.md) 有编译和目录说明。`archive/figure_revision/` 为合稿前 Approach，`archive/original_template/` 为旧模板。**当前以 sections 中的源文件为准**。`review/integration.md` 和 `review/results_check.md` 等早期记录滞后，不能按其未勾选项判断进度 |

在项目根目录使用 PowerShell 可只读查阅另一分支文件，不需要 checkout。若远端有变化，先对照变更范围。

```powershell
git status --short --branch
git rev-parse origin/main
git show 04a4a63d:final_reproduction/final/train.py
git diff --stat 04a4a63d origin/main -- final_reproduction
```

在项目根目录编译。TeX Live 2026、latexmk、BibTeX 和 pdftotext 已可用。此前 Perl 的 Windows locale 回退提示不影响成功编译。

```powershell
Push-Location report_writing
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
Select-String -Path build/main.log -Pattern 'Overfull|undefined|Warning:|Output written|^!'
Pop-Location
git diff --check
```

使用 `\citep`、`\citet` 与 BibTeX（unsrtnat，按首次引用编号）。用 `\label` 和 `\ref` 引用，不要硬编码图号。主文件在 Approach 和 Experiments 前使用 `\clearpage`，Data 3.4、Approach 4.4 和 4.5 有手工分页。全文调整后重新检查浮动体、公式、空白和章节起始页。

## 3. 评分要求和当前各节进度

老师截图说明无篇幅限制，最终报告与代码一起提交。截图写 Dec 15，未核实年份或后续截止安排。摘要为一个段落，包含问题、方法、贡献与关键结果。评分为 Introduction 15%、Related Work 15%、Data 15%、Approach 20%、Experiments 25%、Conclusion 5%、Writing/Formatting 5%。Related Work 至少讨论并正确引用 10 篇文献。Data 要有来源、统计及适当的定性例子。Approach 与 Experiments 合起来需足以复现。实验重在分析、比较和图表；结论需总结发现、经验、未来方向。

| 文件 | 进展与后续 |
|---|---|
| [abstract.tex](sections/abstract.tex) | 已按 Draft B 思路改过，加入 general background，保留 Solver 与 Attention 对比，结尾突出实验发现。用户明确要求最后复查。到时按最终方法、范围、数值和消融定义重新核对，避免泛化过度 |
| [introduction.tex](sections/introduction.tex) | 已精简第四、五段同贡献列表的重复。保留肿瘤免疫相关基因开头、线性混合问题、贡献及结果摘要。后续复查投影消融措辞 |
| [related_work.tex](sections/related_work.tex) | 已核查并改写，按方法关系组织，已从手写 thebibliography 迁到 BibTeX，库中现有 20 条，含 TAPE、DiffFormer。库条数和实际讨论篇数需分开看。后续补 ACC 来源时继续使用 BibTeX |
| [data.tex](sections/data.tex) | 已重写为四节，表 1 改为场景 × 划分，另含总数和 mixtures。保留四处 `% TODO`，等队友答复，见第 6 节 |
| [approach.tex](sections/approach.tex) | 刚完成重写、编译和分页核对。已补公式、两个阶段、变体、消融定义。它是下一步修订 Experiments 的方法依据 |
| [experiments.tex](sections/experiments.tex) | 已合稿，尚未做本轮逐节改写。与前两节重复，有若干旧描述。第 4、5 节列出审阅重点 |
| [conclusion.tex](sections/conclusion.tex) | 尚未逐节修订。需要收敛消融归因、噪声鲁棒性、同供体与跨供体解释，交代局限与未来工作。最后回到摘要 |

## 4. 下一轮优先任务：审阅 Experiments

### 4.1 先打开哪些材料

- [正式实验正文](sections/experiments.tex)、[Approach](sections/approach.tex)、[Data](sections/data.tex)、[最新 PDF](build/main.pdf) 和 [八张正式实验图](figures/experiments/)。
- [实验统计核对表](review/experiment_statistics.csv) 包含 mean、median、observation_unit、n_observations、mean_verified。原始材料在 `incoming/experiments/v2/`，包括 [plot_inputs.zip](incoming/experiments/v2/plot_inputs.zip)、[figure_2_to_8_means.csv](incoming/experiments/v2/figure_2_to_8_means.csv) 和队友的 `NeurIPS_Attention_Experiments_v2.zip`。incoming 默认只留本地。ZIP 内可直接读取 `plot_inputs/{comparisons.json,comparisons_partial.json,pairing.json,ablation.json,noise.csv,external_tissue.csv}`。
- 其他章节原稿在 `incoming/other_sections/v1/report.zip`，原始文献在 `incoming/other_sections/v2/references_supplied.tex`。原稿仅用于追溯。
- **均值与中位数不能混用**。队友 means.csv 提供均值，正文及箱线图主要报告中位数。从 plot_inputs 原始分布或核对表的 median 列引用。用未舍入值计算相对改进，最后再舍入。实验独立稿图号和合稿图号不同，宜按图名与 label 对照。

### 4.2 建议按现有小节逐项审阅

1. **Experimental setup**。删去重复的 5,000 细胞、Dirichlet、ground truth 生成段，引用 Data 表 1。保留 104 个测试批次和公平比较口径。主模型 E1D0 接收 `X,E0,R,A`，先细化表达谱，再重新估计比例，未把 NMF 比例 P0 作为显式输入。补充训练配置、baseline 的适用场景与输入差异、评价聚合单位。逐一确认八种外部方法 MuSiC、BayesPrism、DWLS、PREDE、SECRET、EPIC、Dual Simplex、CDSeqR。每张图只比较相应适用方法，避免声称某一场景同时击败全部八种方法。
2. **Matching NMF profiles to cell types**。引用 Approach 的匹配算法，保留实验现象。三联图的 Pancreas TSP9、Prostate TSP8→TSP25、Eye TSP15→TSP5 分别来自 Train/T157、Train/T363、Validation/T016，是说明性例子。Prostate 与 Approach 图 2 有重复，讨论如何压缩文字，暂不删图。最终测试集复算中 54 个完整参考批次均全匹配，50 个缺参考批次均恰好留一个未匹配，且与真值对齐后的缺失类型一致。**尚未逐一核实每个已匹配成分的生物学标签准确率**，不能把此统计称为 100% 类型识别率。若要新增结果，先复核并保留计算依据。
3. **Proportion and expression estimates**。区分 NMF、Solver、Attention 内部比较和外部方法比较。解释跨供体时对参考偏移的敏感性，保留同供体下 Solver 更优、完整同供体时 Attention 在所示外部对比中排名靠后的结果。跨供体总体 expression MAE 与 NMF 接近，主要提升在比例。参考偏移是合理解释，尚无独立因果检验。
4. **Ablation / depth and inputs**。按第 5 节准确解释两种消融和六个架构。E1D0 是主模型。Single-cell input 应优先与 E1D1 比，Bulk input 与 E1D0 比。统一术语为 bulk self-attention，避免把 D 当作完整 Transformer decoder。对照旧图例保留可识别的名字。
5. **Noise sensitivity**。单独在 52 个 clean test batches 做 18 个指定噪声水平（0 到 3 倍 RMS）。零水平每批 1 次，非零每批 3 次，共 156 次/非零水平。每次重做 NMF、匹配、真值对齐和推理。先在每批内平均重复，再跨 52 批报告 median 和 IQR。不能把 156 当独立批次数。0.15、0.45、1.0 对应比例 MAE 约 1.68、3.38、8.25 pp。把观察到的数值写清楚，勿把 15% 写成普遍鲁棒性阈值。
6. **Transfer to an unseen tissue**。单个 ACC batch 的 100 个 mixtures，对照恰好是所有 17 个同供体、完整参考、无额外噪声的测试批次（1,700 mixtures），不是整个测试集。预测表达谱每批共享，评价时逐 mixture 对照该次实际抽到的细胞表达均值。相对误差为各基因和类型的绝对误差均值除以同一 mixture 的真实表达均值再乘 100。区别于主实验的批次级表达目标，也不同于逐类型相对误差再求均值。单外部批次只支持有限的迁移观察。

### 4.3 实验图与数据口径

当前合稿图 1、2 为 Approach。实验图按正文出现顺序为图 3–10。下表使用文件名，重排后请以正文自动编号为准。

| 文件 | 内容 | 首要核对点 |
|---|---|---|
| pairing.jpg | 三个 RMSE 示例 | 说明性案例来源和配对框 |
| refinement.png | 三种内部方法、四种场景 | 每个 mixture 的比例误差与每个类型的表达误差 |
| proportions.png | 外部方法比例比较 | 方法集合随场景变化，区分 pp 与相对百分比 |
| expression.jpg | 跨供体表达比较 | Original 含义、整体与缺失类型分开 |
| ablation.png | 两项消融 | 训练流程也有差别 |
| architecture.png | 六个架构 | 对照基准和输入差异 |
| noise.jpg | 噪声曲线 | 横轴 SD/RMS，阴影为跨批次 IQR |
| external.png | ACC 对照 | 17 个匹配条件的 test batches，纵轴为相对表达误差百分比 |

主实验每个 mixture 的比例 MAE 为跨 K 种类型的绝对误差平均乘 100，单位 percentage points（pp）。每个 batch 中每个类型的表达 MAE 为跨 800 个基因的绝对误差平均，单位为归一化表达量。然后分别汇总中位数。图中 n 表示 batch 数，箱线图内观测数量另计。RMSE 用于配对。四场景的已核对数据如下，最后一列为主模型表达 MAE，其余误差为比例 MAE。

| 场景 | Train / Val / Test | 测试 mixture / 类型谱数 | NMF | Solver | E1D0 | E1D0 表达 |
|---|---|---|---:|---:|---:|---:|
| 同供体完整 regular | 112 / 26 / 34 | 3400 / 208 | 0.842287 | 0.472197 | 0.672251 | 0.139160 |
| 同供体缺一 masked | 112 / 26 / 34 | 3400 / 208 | 0.819445 | 0.506597 | 0.653595 | 0.135471 |
| 跨供体完整 cross_donor | 86 / 12 / 20 | 2000 / 112 | 0.783544 | 2.871373 | 0.613571 | 0.160097 |
| 跨供体缺一 cross_donor_unknown | 72 / 12 / 16 | 1600 / 92 | 0.865372 | 2.730674 | 0.697190 | 0.180607 |

跨供体两场景相对 NMF 的比例 MAE 降幅分别约 21.7% 和 19.4%。跨供体缺失类型单独的表达 MAE 约 0.216，CDSeqR 约 0.238。全体方法的排序、噪声数值和 ACC 结果在定稿前再用原始分布核对。上表仅是定位信息，不代表用户要求把所有数值再做一张论文表格。

## 5. 已核实的方法与复现细节

以 [sections/approach.tex](sections/approach.tex) 为完整公式来源。以下是容易在 Experiments 和 Conclusion 中写错的要点。

- 约定 X 为 M×G，P 为 M×K，E 为 K×G，R 为 J×G，A 为 K×J 部分一一匹配。已知 K，包括参考缺失的类型。参考完整指覆盖所有 bulk 类型，允许有额外参考。真实比例 P*、批次表达谱 E* 来自采样。有限细胞抽样使干净 bulk 也只近似等于 P*E*。
- NMF 对每个基因除以经正均值下四分位数托底的均值四次方根。NNDSVDar 初始化，coordinate descent，tol 1e-4，seed 42，常规上限 8,000、必要时重试 24,000。不要误抄模块默认 3,000。校准 loading 并逐行归一化得到 P0，固定 P0 在原尺度上按基因 NNLS 得到 E0。
- 参考配对按原始 RMSE 矩阵，先双向最近再单向最近，各轮误差升序、无冲突才接受，允许未匹配，无固定误差阈值。监督和评价另用 E0 对 E* 的全局最小代价一一分配，等序重排 P*、E*，NMF、Solver 和 Attention 共用初始对齐，不按最终输出分别重新挑最佳排列。推理不接触真值。已核对前列腺图的 3.03、26.66 及成分 1 对应 prostate epithelium。
- Solver 从 P0、E0 出发，固定按匹配参考细胞方差及 P0 平均比例平方计算的基因权重，参考惩罚 0.005。顺序更新已匹配和未匹配表达谱，再做比例单纯形约束加权最小二乘。两块 proximal 系数 1.5、1e-8，目标相对变化 ≤2e-5 且最大比例变化 ≤2e-4 时停止，上限 1,000。依赖额外方差数据，不能说与 Attention 输入信息完全相同。具体公式已写在 4.3。
- Attention 主模型 E1D0。单头、归一化 Q/K 输入、保留 V 输入尺度、分数乘 4、匹配参考加 2、其他参考屏蔽、残差后截断负值。Q/K 恒等、V 零初始化。学习 gene scales 和 ridge 的两个 MLP 各为 3→32→1，SiLU。共享映射保持其输入处的线性混合关系。无正则、满行秩和精确混合时才有理想右逆恢复解释。正式行文优先称 **learned shared projection**，不要声称实际映射是严格的正交投影矩阵。
- 最终评分用两个 14×14 参数矩阵的左上 K×K 块，点积后 **clip and normalize**，全非正时返回 1/K。八个 checkpoint 均为 `clip_normalize`，不能误改为 softmax 或欧氏 simplex projection。
- Stage 1 固定 E0 对每个 mixture 重新 NNLS、归一化得到代理比例，与 P0 有别。只训练两个投影网络，代理比例 MSE 加 0.01 倍投影谱 Gram 矩阵与单位阵的 MSE。Stage 2 用对齐真值，比例 MSE 加 0.01 倍表达 MSE，去掉 Gram 项。同步随机打乱基因，成分和匹配行同序打乱，算损失前还原输出。各阶段按最低验证损失选 checkpoint。
- 六个架构共享同一次预训练所得的 **projection 参数**，各自独立联合训练。E1D0、E1D1、E2D0、E2D1 的数字依次为 reference-aware encoder 层数和 bulk self-attention 层数。Single-cell input 在 E1D1 基础上每参考类型至多加 10 个细胞，还有专用访问规则。Bulk input 在 E1D0 基础上加 10 个 mixtures。
- **Frozen attention** 直接评价 Stage 1 checkpoint，绕过 encoder，评分映射恒等，没有第二阶段联合监督。**No orthogonal projection** 用按表达谱范数平方缩放的直接点积替代学习投影，仍有共享坐标变换，跳过第一阶段，剩余模块做 Stage 2。两项消融同时改变模块与训练，不能将全部差异归因于某个单一组件或正交损失。图名可以保留，正文准确界定。检查过保存权重的 epoch 为 Stage 1 第 11、E1D0 第 867、无学习投影第 881，均是选中轮次，不代表总训练轮数。
- 训练实现供 Experiments 取用。AdamW，seed 42，weight decay 0，每 4 个批次累积梯度，梯度范数裁剪 1。Stage 1 学习率 1e-3，至少 20 epochs，plateau patience 12，最多减半 2 次，最终 patience 12。Stage 2 投影 1e-4、encoder 和可选 bulk attention 2e-5、cross scoring 6e-5，至少 160 epochs，patience 26，最多减半 4 次，最终 patience 55。正文优先讲关键参数，避免与 4.3–4.5 重复。

## 6. Data 的待确认事项和数据边界

用户表示会向队友询问三类问题，另有一处上游版本确认。**尚未收到答复**，已写入 [data.tex](sections/data.tex) 四处 LaTeX TODO 注释。新会话如收到答复，先核实再同步正文、注释和受影响章节，不要替队友推测。

1. **上游流程版本**。当前依据 main 的 `code/bulk_generation/` 与历史规则，按组织和供体分组，至少 1,000 个细胞，剔除占比低于 1% 的类型，单细胞总量归一化至 10,000，按规则合并亚型，再按相对特异性轮流选 800 个不同基因。最终包没有完整原始单细胞矩阵，仍需确认最终导出沿用这些规则。
2. **主数据 reference pool**。bulk 从每种类型随机排列的后半细胞采样，reference 从上游 `cellTypeExpr.txt` 读取。需确认参考均值用前半细胞还是全部细胞。不能以 donor-disjoint 或 Solver 方差用了保留细胞推断主参考均值与 bulk 严格无重叠。ACC 明确使用独立保留细胞。
3. **噪声例外**。86 个 noisy regular 中 78 个符合 1–5% 随机流，8 个符合 0.5–2.5% 随机流，分别为 Train/T069、T210、T242、T277，Validation/T047、T073，Test/T007、T010。其中 Train/T069、Validation/T073、Test/T010 低于 1%。暂写观测范围 0.72–4.97%。需问特殊批次来源和最终训练是否直接采用这些记录。不要为了统一口径改数据。masked 为 0.5–2.5%。两个跨供体场景初始 0.5–2.5%，最终对 109 个带噪批次按相同随机流将噪声幅度加倍至 1–5%，重新分解并匹配。
4. **ACC 来源**。需准确 CELLxGENE dataset 名称、ID/链接、原论文、供体和细胞数、排除 cerebral cortex endothelial cell 与 vascular leptomeningeal cell 的原因。当前已核实 10 种细胞、800 基因、100 mixtures、完整同供体参考、无额外噪声，独立于 562 批次。

其他重要边界：

- Tabula Sapiens 2.0 原图谱约 110 万细胞、24 位供体、28 个组织。最终 benchmark 为 86 个 bulk 组织–供体组合，19 位供体、24 个组织；K 为 3–10，中位数 6。899 个候选剔除 337 个跨集合供体对，Train/Val/Test 为 382/76/104 批、13/3/3 位供体，共 56,200 mixtures。bulk 和 reference 两种角色都无跨集合供体重叠，但组织可重复。
- 每批 100 mixtures，每个有放回抽 5,000 次，先每类型一次，再对剩余部分按 Dirichlet(1) 和最大余数法分配。每个场景、每个划分一半 clean 一半 noisy，281 对实际比例矩阵均不同，勿写成同一个样本的配对加噪。
- 同供体缺一为随机隐藏。跨供体缺一共 100 批，其中 86 批有 bulk 专属类型，14 批人工隐藏共享类型。marker panel 在隐藏前选定，50 个缺参考的测试批次均保留缺失类型的 marker。结果支持已知 K 和既定 panel 下的成分恢复，不能扩展为完全未知类型发现、自动估计 K 或真实临床 bulk 泛化。

## 7. 代码索引、证据强度和完稿顺序

从 [final_reproduction](https://github.com/Nai-Long-sjtu/AI_foundation_final_project/tree/04a4a63d/final_reproduction) 开始，优先沿最终入口追踪实际参数覆盖。以下路径相对该目录。

| 任务 | 路径 |
|---|---|
| 初始数据与最终处理 | `train_sample_splitted_balanced/{split_records,split_summary}.json`，`assets/generation.json`，`final/{prepare_dataset,noise_increase}.py`。仓库保存的是初始矩阵，运行时才生成最终 dataset |
| 采样与划分 | `final_code/preparation/bulk_generation/{generate_train_samples,generate_bulk,run_acc_filtered_bulk}.py`、`final_code/preparation/balanced_split.py`。历史补充见 [97058eae 的 preparation](https://github.com/Nai-Long-sjtu/AI_foundation_final_project/tree/97058eae/final_code/preparation)，包括 merge_rules.txt 和 generate_overlap_cross_donor.py |
| NMF、配对与 Solver | `final_code/deconvolution/NMF/{nmf,pair_celltype}.py`，`final_code/deconvolution/{alternating_deconvolution,balanced_numerical_evaluation,replay_solver}.py` |
| 模型与训练 | `final/train.py`、`final/train_architecture.py`、`final/train_no_orthogonal.py`，`final_code/deconvolution/models/{model,model_variants,train,train_base_initializations,train_clip_normalize_variants,train_balanced_ablation}.py`，`model/` 保存 8 个权重 |
| 评测与绘图 | `final/{numerical,figures}.py`，`final_code/plot/{update_balanced_figures,ablation,export_inputs}.py`，`final_code/deconvolution/compare_e1d0.py`，`final_code/external_methods/`。不要仅看模块默认值或旧版脚本 |

**已完成的验证**　此前读取全部 562 个初始批次的矩阵、比例和供体记录，复算参考匹配与真值排列均吻合，核对全部 109 个带噪跨供体随机流。按最终流程复算前列腺图。检查八份 checkpoint 元数据。读取最终 E1D0 权重后独立用 NumPy 实现前向计算，104 测试批次四场景的比例与表达中位数在报告精度下和 comparisons.json 一致。相关计算主要在内存完成，没有另存验证脚本。未重新训练全部模型、重跑全部 baseline 或从完整原始单细胞数据端到端再生成。不要将前述核查表述为全流程复现。

**完稿顺序**　Experiments 只读审阅 → 确认后修改、编译 → Conclusion → 处理队友答复及文献缺口 → 复核跨章术语、数据、引用、所有图注和结果推断 → 与用户讨论是否需要方法比较表或补充图 → 最后复查 Abstract 和 Introduction 的结果摘要 → 全文编译、视觉排版和提交材料检查。最终交付报告与代码前再确认用户意向，当前没有上传或对外发送任务。

## 8. 可直接发给下一会话的开场语

> 请先阅读工作区 report_writing/handoff.md 和当前正式稿。我们已完成到 Approach，接下来先结合全文、老师要求、GitHub main 的 final_reproduction 及本地 plot_inputs，逐节审阅 Experiments and Results。请核查方法与实验衔接、统计单位、实际数字、图文一致性、公平比较和消融归因，区分必须修正与建议增强，先不用改文件。若有更新的队友材料，我会另外提供。
