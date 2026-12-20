# 课程 Final Report 与 HTML Slides 交接

> **接手位置**　正式报告已完成各章第一轮修改、两轮全文一致性修改、Approach 可读性重写及附录整合。最后一次操作只替换了图 3 并重新编译。**下一项工作是另开会话准备课堂 HTML Slides**，按启动提示先读材料、讨论展示目标和故事线。报告尚未最终定稿，Abstract 明确保留到最后。用户的新指令和工作区实文件优先。

## 1. 新会话从这里开始

项目根目录为 `D:\SHIXING\人智基\final_project`，下文报告路径相对 `report_writing/`。交接文件只供内部使用。三人合作，用户负责 Approach 和整篇合稿，队友分别负责 Experiments 和其他章节。简体中文讨论，关键术语保留英文。

1. 阅读 [主文件](main.tex) 和 [正式源稿](sections/) 中的 abstract、introduction、related_work、data、approach、experiments、conclusion、appendix。结合 [当前 PDF](build/main.pdf) 和 [方法图](figures/approach/)、[实验图](figures/experiments/) 看完整叙事。若本地缺少被忽略的 PDF，以正式源文件为准。
2. 先理解任务。给定同一批混合样本的基因表达和可能缺失类型或来自其他供体的参考，联合恢复各类型的共享表达谱与每个样本的细胞比例。课堂展示要让有 AI 基础、缺少生物信息学背景的同学听懂动机、方法与发现。
3. **Slides 还未制作**。当前没有 `presentation/`。上一轮只起草了新会话启动 prompt。第一阶段按该 prompt 先分析，给出展示重点、可删减内容、适合动画的例子、初步故事线和需确认的信息，暂不建文件。老师的课堂展示要求、总时长、语言、三人分工、页面数量和视觉风格尚待确认。报告评分要求不能直接当作展示要求。
4. 用户主导整体感觉和内容取舍。计划依次讨论故事线与大纲、风格与技术方案、代表性样页，再制作完整 Slides、动画与讲稿，最后实测浏览器、全屏和备用 PDF。后续在项目根目录独立的 `presentation/` 下开发，优先 Windows 本地离线运行、16:9、大字号、键盘翻页与分步演示。Reveal.js 或自定义 HTML 等方案尚未选定。
5. 展示可从“肿瘤中免疫相关基因表达升高，究竟是免疫细胞更多，还是每个细胞表达更高？”切入。动画候选包括细胞混合与解卷积、前列腺配对冲突、80%/20% 混合在共享坐标系中的理想恢复。此例为教学示意，不能当作实测结果。实验优先讲同供体与跨供体表现反转，以及表达误差相近时比例误差仍会相差很大。不要把论文逐段搬上屏幕。

## 2. 工作区与已定原则

- 当前分支 `Shi_GPU`，报告版本已提交至 `10409bdd`（paper fianl version）。本次交接更新只写工作区。接手时先查 Git 状态，以工作区最新文件为准，保留所有暂存及未暂存修改，不切分支、不擅自提交、推送、上传 Overleaf 或发布。
- 实验与方法核验基准为 [final_reproduction 快照](https://github.com/Nai-Long-sjtu/AI_foundation_final_project/tree/04a4a63d7b62882975e4143353c44aba0fcc8e8c/final_reproduction)。本次查到本地 `origin/main` 为 `4206a21152c6688977d63abc1dfc2f14debeb3ce`，该目录相对基准仅改动 `final_code/plot/common.py`、`pairing.py`。未重新获取远端。不要默默更换实验版本。
- 正式标题为 Semi-reference Cellular Deconvolution Based on NMF and Attention。作者顺序 Xiuyuan Lu、Xiang Shi、Chenyu Zhang。标题候选尚未采纳。
- 保留用户最新八张实验图和两张方法图。图 3 又单独更新过，用户说明数值不变。Slides 需要重绘时用真实数据，在展示目录另存，不能覆盖报告图、训练数据或原始分布。不要擅自重训、重生成数据或声称图片与某次 Git 提交字节一致。
- 先前会话「Approach Writing」「Approach 修改」和合稿前 [旧稿](archive/figure_revision/sections/approach.tex) 可供理解写作风格，算法以最终调用路径为准。旧稿的欧氏 simplex projection 和前列腺数字已过时。`archive/`、早期 `review/integration.md`、`review/results_check.md` 均不代表当前进度。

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

使用 `\citep`、`\citet` 与 BibTeX（unsrtnat，按首次引用编号）。用 `\label` 和 `\ref` 引用，不要硬编码图号。正文以自然分页和 `\FloatBarrier` 控制浮动体。避免恢复曾造成第 5 页半页留白的强制分页。附录在参考文献后另起页。

## 3. 报告进度与阅读地图

老师截图说明无篇幅限制，最终报告与代码一起提交。截图写 Dec 15，未核实年份或后续截止安排。摘要为一个段落，包含问题、方法、贡献与关键结果。评分为 Introduction 15%、Related Work 15%、Data 15%、Approach 20%、Experiments 25%、Conclusion 5%、Writing/Formatting 5%。Related Work 至少讨论并正确引用 10 篇文献。Data 要有来源、统计及适当的定性例子。Approach 与 Experiments 合起来需足以复现。实验重在分析、比较和图表；结论需总结发现、经验、未来方向。

最新 [PDF](build/main.pdf) 共 16 页，最后编译日志无未定义引用或 overfull 警告。页码供定位，修改后以实际 PDF 为准。

| 章节 | 现状和约定 |
|---|---|
| [Abstract](sections/abstract.tex)，第 1 页 | 早期 Draft B，后续刻意未动。**最后定稿**。当前仍有旧的投影消融归因和较宽泛的参考利用结论，制作 Slides 优先参考新版实验和结论。 |
| [Introduction](sections/introduction.tex)，第 1–2 页 | 保留肿瘤例子、混合模型和三项贡献。已同步推理输入、比较范围、表达误差与消融描述。 |
| [Related Work](sections/related_work.tex)，第 2–3 页 | 按方法关系组织，无 subsection。上轮统计本节引用 19 篇，全文 20 篇。文献出版信息仍待最后逐条复核。 |
| [Data](sections/data.tex)，第 3–5 页 | 表 1 含四场景与供体划分。已补参考细胞重叠、跨供体构造、测试组织分布。剩余三处 TODO 见第 6 节。暂未增数据流程图。 |
| [Approach](sections/approach.tex)，第 5–8 页 | 已按方案 C 完成。五小节、两张原图，独立公式从 13 个减至 5 个，依次为混合模型、Solver 目标、注意力更新、共享投影、联合训练损失。保留先讲直觉再给公式的写法，读者跳过公式也应理解技术路线。 |
| [Experiments and Results](sections/experiments.tex)，第 8–12 页 | 六小节与图 3–10 已改完，含匹配统计、外部基线、消融表达误差及实验边界。 |
| [Conclusion](sections/conclusion.tex)，第 13 页 | 已重写。完整覆盖不保证参考可靠，表达谱准确也不保证比例准确。强调已知 K、遮蔽前选基因、细胞重叠、组织差异和真实 bulk 验证局限。 |
| [References](references.bib)，第 13–14 页 | BibTeX 自动编号。 |
| [Appendix](sections/appendix.tex)，第 15–16 页 | A 是实现与训练细节，B 是方法比较、六种架构及消融。**方法对比表已落地**，第 16 页表 2 包含 NMF、Solver、E1D0 和八个外部方法。横线仅表示该比较未报告。 |

## 4. 实验结果与展示素材

### 4.1 数据依据

- [正式实验正文](sections/experiments.tex)、[Approach](sections/approach.tex)、[Data](sections/data.tex)、[最新 PDF](build/main.pdf) 和 [八张正式实验图](figures/experiments/)。
- [实验统计核对表](review/experiment_statistics.csv) 包含 mean、median、observation_unit、n_observations、mean_verified。原始材料在 `incoming/experiments/v2/`，包括 [plot_inputs.zip](incoming/experiments/v2/plot_inputs.zip)、[figure_2_to_8_means.csv](incoming/experiments/v2/figure_2_to_8_means.csv) 和队友的 `NeurIPS_Attention_Experiments_v2.zip`。incoming 默认只留本地。ZIP 内可直接读取 `plot_inputs/{comparisons.json,comparisons_partial.json,pairing.json,ablation.json,noise.csv,external_tissue.csv}`。
- 其他章节原稿在 `incoming/other_sections/v1/report.zip`，原始文献在 `incoming/other_sections/v2/references_supplied.tex`。原稿仅用于追溯。
- **均值与中位数不能混用**。队友 means.csv 提供均值，正文及箱线图主要报告中位数。从 plot_inputs 原始分布或核对表的 median 列引用。用未舍入值计算相对改进，最后再舍入。实验独立稿图号和合稿图号不同，宜按图名与 label 对照。

### 4.2 已核对的解释与边界

- **比较范围**。图 4 是 NMF、Solver、E1D0。图 5 不含 NMF。PREDE、SECRET、EPIC 在四场景均参评，MuSiC、BayesPrism、DWLS 只在完整参考时参评，Dual Simplex、CDSeqR 只在缺参考时参评。参考输入和缺失谱评价详见表 2。
- **部分配对**。图 3 的 Pancreas TSP9、Prostate TSP8→TSP25、Eye TSP15→TSP5 分别为 Train/T157、Train/T363、Validation/T016。复核 104 个测试批次时按最终噪声处理重算 18 个带噪跨供体批次。54 个完整参考批次全部配对，50 个缺参考批次各留下一个成分并对齐缺失类型。570 个接受配对均与真值对齐结果一致。这是既定 K 和 marker panel 下的一致性，不能称为普遍的细胞类型识别准确率。**图 3 已换新**，新图移除了旧副标题，现图注仍解释旧标签 “Full match”，待下次获准编辑报告时清理，上次要求只换图。
- **主结果**。同供体 Solver 优于 E1D0，完整同供体 E1D0 在图 5A 中排最后（MuSiC 0.336 pp）。跨供体 E1D0 优于 NMF、Solver 与各场景参评的外部基线。最佳外部方法分别为 BayesPrism 2.544 和 CDSeqR 0.976 pp。排名不含架构变体。完整同供体参考与 NMF 的表达 MAE 为 0.069 和 0.155，完整跨供体为 0.792 和 0.151。参考偏移可解释部分现象，不能独立归因于供体身份、参考惩罚或模型学会判断参考质量。
- **消融与架构**。无学习投影变体同时跳过预训练。四场景的表达 MAE 与 E1D0 相差均不到 0.007，但比例 MAE 从 0.61–0.70 升至 11.20–12.30 pp。完整跨供体例子为表达 0.160→0.153、比例 0.614→12.297 pp。Frozen attention 比例为 0.83–0.91 pp。E1D0 和 E2D0 各场景比例中位数差均小于 0.002 pp。Single-cell input 对照 E1D1，Bulk input 对照 E1D0。
- **噪声**。52 个 clean test batches，18 个水平（0–3 倍 RMS）。零噪声每批一次，非零每批三次。重做 NMF、匹配、推理与真值对齐，整矩阵 MAE 在批内平均重复后，跨 52 批取中位数和 IQR。0.15、0.20、0.45、1.0 对应比例 MAE 约 1.68、1.96、3.38、8.25 pp。不能把 156 次当独立批次或把 15% 当普遍阈值。
- **外部组织**。一个 ACC 批次的 100 个 mixtures，对照为全部 17 个同供体、完整参考、无额外噪声的测试批次（1,700 mixtures）。比例 MAE 1.105 vs. 0.640 pp，相对表达 MAE 10.14% vs. 11.17%。后者逐 mixture 对照实际抽到的细胞类型均值，以跨基因和类型的 MAE 除以对应真实表达均值再乘 100。两组预测均为批内共享表达谱。仅有初步迁移观察。

### 4.3 实验图与数据口径

以正式 TeX 引用为准，目录中同名旧 PNG 不用于比例比较或架构图。当前合稿图 1、2 为 Approach。实验图按正文出现顺序为图 3–10。下表使用文件名，重排后请以正文自动编号为准。

| 文件 | 内容 | 首要核对点 |
|---|---|---|
| pairing.jpg | 三个 RMSE 示例 | 说明性案例来源和配对框 |
| refinement.png | 三种内部方法、四种场景 | 每个 mixture 的比例误差与每个类型的表达误差 |
| proportions.jpg | 外部方法比例比较 | 方法集合随场景变化，区分 pp 与相对百分比 |
| expression.jpg | 跨供体表达比较 | Original 含义、整体与缺失类型分开 |
| ablation.png | 两项消融 | 训练流程也有差别 |
| architecture.jpg | 六个架构 | 对照基准和输入差异 |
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

正文见 [Approach](sections/approach.tex)，详细公式和训练设置见 [Appendix](sections/appendix.tex)。

- 约定 X 为 M×G，P 为 M×K，E 为 K×G，R 为 J×G，A 为 K×J 部分一一匹配。已知 K，包括参考缺失的类型。参考完整指覆盖所有 bulk 类型，允许有额外参考。真实比例 P*、批次表达谱 E* 来自采样。有限细胞抽样使干净 bulk 也只近似等于 P*E*。
- NMF 对每个基因除以经正均值下四分位数托底的均值四次方根。NNDSVDar 初始化，coordinate descent，tol 1e-4，seed 42，常规上限 8,000、必要时重试 24,000。不要误抄模块默认 3,000。校准 loading 并逐行归一化得到 P0，固定 P0 在原尺度上按基因 NNLS 得到 E0。
- 参考配对按原始 RMSE 矩阵，先双向最近再单向最近，各轮误差升序、无冲突才接受，允许未匹配，无固定误差阈值。监督和评价另用 E0 对 E* 的全局最小代价一一分配，等序重排 P*、E*，NMF、Solver 和 Attention 共用初始对齐，不按最终输出分别重新挑最佳排列。推理不接触真值。已核对前列腺图的 3.03、26.66 及成分 1 对应 prostate epithelium。
- Solver 从 P0、E0 出发，固定按匹配参考细胞方差及 P0 平均比例平方计算的基因权重，参考惩罚 0.005。顺序更新已匹配和未匹配表达谱，再做比例单纯形约束加权最小二乘。两块 proximal 系数 1.5、1e-8，目标相对变化 ≤2e-5 且最大比例变化 ≤2e-4 时停止，上限 1,000。依赖额外方差数据，不能说与 Attention 输入信息完全相同。具体公式已写在 4.3。
- Attention 主模型 E1D0。单头、归一化 Q/K 输入、保留 V 输入尺度、分数乘 4、匹配参考加 2、其他参考屏蔽、残差后截断负值。Q/K 恒等、V 零初始化。学习 gene scales 和 ridge 的两个 MLP 各为 3→32→1，SiLU。共享映射保持其输入处的线性混合关系。无正则、满行秩和精确混合时才有理想右逆恢复解释。正式行文优先称 **learned shared projection**，不要声称实际映射是严格的正交投影矩阵。
- 最终评分用两个 14×14 参数矩阵的左上 K×K 块，点积后 **clip and normalize**，全非正时返回 1/K。八个 checkpoint 均为 `clip_normalize`，不能误改为 softmax 或欧氏 simplex projection。
- Stage 1 固定 E0 对每个 mixture 重新 NNLS、归一化得到代理比例，与 P0 有别。只训练两个投影网络，代理比例 MSE 加 0.01 倍投影谱 Gram 矩阵与单位阵的 MSE。Stage 2 用对齐真值，比例 MSE 加 0.01 倍表达 MSE，去掉 Gram 项。同步随机打乱基因，成分和匹配行同序打乱，算损失前还原输出。各阶段按最低验证损失选 checkpoint。
- 六个架构共享同一次预训练所得的 **projection 参数**，各自独立联合训练。E1D0、E1D1、E2D0、E2D1 的数字依次为 reference-aware encoder 层数和 bulk self-attention 层数。Single-cell input 在 E1D1 基础上每参考类型至多加 10 个细胞，还有专用访问规则。Bulk input 在 E1D0 基础上加 10 个 mixtures。
- **Frozen attention** 直接评价 Stage 1 checkpoint，绕过 encoder，评分映射恒等，没有第二阶段联合监督。**No orthogonal projection** 用按表达谱范数平方缩放的直接点积替代学习投影，仍有共享坐标变换，跳过第一阶段，剩余模块做 Stage 2。两项消融同时改变模块与训练，不能将全部差异归因于某个单一组件或正交损失。图名可以保留，正文准确界定。检查过保存权重的 epoch 为 Stage 1 第 11、E1D0 第 867、无学习投影第 881，均是选中轮次，不代表总训练轮数。
- 训练实现供 Experiments 取用。AdamW，seed 42，weight decay 0，每 4 个批次累积梯度，梯度范数裁剪 1。Stage 1 学习率 1e-3，至少 20 epochs，plateau patience 12，最多减半 2 次，最终 patience 12。Stage 2 投影 1e-4、encoder 和可选 bulk attention 2e-5、cross scoring 6e-5，至少 160 epochs，patience 26，最多减半 4 次，最终 patience 55。

## 6. Data 已确认事实与待核实事项

- **主参考来源已由用户确认**。Tabula Sapiens 的 R 是参考供体每类全部保留细胞的均值，同供体时包含 bulk 采样池。Solver 的类型内方差使用随机排列前半细胞，MuSiC 使用前半细胞的互不重叠分组。ACC 参考使用独立保留细胞。供体划分隔离和同供体场景内的细胞重叠可以同时成立。
- **训练真值已核实**。每个 mixture 内先计算各类抽样细胞均值，再按该类抽样数加权汇总整批 100 个 mixtures，得到训练与主实验的 E*。输入参考 R、批次真值 E* 和外部评价的逐 mixture 真值须分开。
- **跨供体构造与比较边界**。118 个完整跨供体批次中 14 个直接覆盖原始类型，104 个取交集，其中 90 个减少了 bulk 供体参与混合的类型。两种同供体测试各覆盖 12 个组织，两种跨供体测试各只覆盖 Bladder、Lung、Muscle。三位测试供体，批次内共享细胞池，不把 10,400 个 mixtures 当作独立生物学重复。四种场景不能当作严格配对的单因素实验。

[Data](sections/data.tex) 中仅余三处 TODO，均不阻断 Slides 策划。

1. **上游流程版本**。当前依据 main 的 `code/bulk_generation/` 与历史规则，按组织和供体分组，至少 1,000 个细胞，剔除占比低于 1% 的类型，单细胞总量归一化至 10,000，按规则合并亚型，再按相对特异性轮流选 800 个不同基因。最终包没有完整原始单细胞矩阵，仍需确认最终导出沿用这些规则。
2. **噪声例外**。86 个 noisy regular 中 78 个符合 1–5% 随机流，8 个符合 0.5–2.5% 随机流，分别为 Train/T069、T210、T242、T277，Validation/T047、T073，Test/T007、T010。其中 Train/T069、Validation/T073、Test/T010 低于 1%。暂写观测范围 0.72–4.97%。需问特殊批次来源和最终训练是否直接采用这些记录。不要为了统一口径改数据。masked 为 0.5–2.5%。两个跨供体场景初始 0.5–2.5%，最终对 109 个带噪批次按相同随机流将噪声幅度加倍至 1–5%，重新分解并匹配。
3. **ACC 来源暂缓**。队友只确认平台为 CELLxGENE，用户要求暂不讨论。后续若恢复核验，需准确 CELLxGENE dataset 名称、ID/链接、原论文、供体和细胞数、排除 cerebral cortex endothelial cell 与 vascular leptomeningeal cell 的原因。当前已核实 10 种细胞、800 基因、100 mixtures、完整同供体参考、无额外噪声，独立于 562 批次。

其他重要边界：

- Tabula Sapiens 2.0 原图谱约 110 万细胞、24 位供体、28 个组织。最终 benchmark 为 86 个 bulk 组织–供体组合，19 位供体、24 个组织；K 为 3–10，中位数 6。899 个候选剔除 337 个跨集合供体对，Train/Val/Test 为 382/76/104 批、13/3/3 位供体，共 56,200 mixtures。bulk 和 reference 两种角色都无跨集合供体重叠，但组织可重复。
- 每批 100 mixtures，每个有放回抽 5,000 次，先每类型一次，再对剩余部分按 Dirichlet(1) 和最大余数法分配。每个场景、每个划分一半 clean 一半 noisy，281 对实际比例矩阵均不同，勿写成同一个样本的配对加噪。
- 同供体缺一为随机隐藏。跨供体缺一共 100 批，其中 86 批有 bulk 专属类型，14 批人工隐藏共享类型。marker panel 在隐藏前选定，50 个缺参考的测试批次均保留缺失类型的 marker。结果支持已知 K 和既定 panel 下的成分恢复，不能扩展为完全未知类型发现、自动估计 K 或真实临床 bulk 泛化。

## 7. 代码索引和核验范围

从 [final_reproduction](https://github.com/Nai-Long-sjtu/AI_foundation_final_project/tree/04a4a63d/final_reproduction) 开始，优先沿最终入口追踪实际参数覆盖。以下路径相对该目录。

| 任务 | 路径 |
|---|---|
| 初始数据与最终处理 | `train_sample_splitted_balanced/{split_records,split_summary}.json`，`assets/generation.json`，`final/{prepare_dataset,noise_increase}.py`。仓库保存的是初始矩阵，运行时才生成最终 dataset |
| 采样与划分 | `final_code/preparation/bulk_generation/{generate_train_samples,generate_bulk,run_acc_filtered_bulk}.py`、`final_code/preparation/balanced_split.py`。历史补充见 [97058eae 的 preparation](https://github.com/Nai-Long-sjtu/AI_foundation_final_project/tree/97058eae/final_code/preparation)，包括 merge_rules.txt 和 generate_overlap_cross_donor.py |
| NMF、配对与 Solver | `final_code/deconvolution/NMF/{nmf,pair_celltype}.py`，`final_code/deconvolution/{alternating_deconvolution,balanced_numerical_evaluation,replay_solver}.py` |
| 模型与训练 | `final/train.py`、`final/train_architecture.py`、`final/train_no_orthogonal.py`，`final_code/deconvolution/models/{model,model_variants,train,train_base_initializations,train_clip_normalize_variants,train_balanced_ablation}.py`，`model/` 保存 8 个权重 |
| 评测与绘图 | `final/{numerical,figures}.py`，`final_code/plot/{update_balanced_figures,ablation,export_inputs}.py`，`final_code/deconvolution/compare_e1d0.py`，`final_code/external_methods/`。不要仅看模块默认值或旧版脚本 |

**已完成的验证**　此前读取全部 562 个初始批次的矩阵、比例和供体记录，复算参考匹配与真值排列均吻合，核对全部 109 个带噪跨供体随机流。按最终流程复算前列腺图。检查八份 checkpoint 元数据。读取最终 E1D0 权重后独立用 NumPy 实现前向计算，104 测试批次四场景的比例与表达中位数在报告精度下和 comparisons.json 一致。相关计算主要在内存完成，没有另存验证脚本。未重新训练全部模型、重跑全部 baseline 或从完整原始单细胞数据端到端再生成。不要将前述核查表述为全流程复现。

## 8. 报告后续工作（与 Slides 分开）

- 仅在用户回到报告任务后处理。继续保留用户对标题和整体风格的主导权。核对剩余 TODO、图 3 图注、文献元数据与全文引用，评估小字号图例。方法对比表已经完成，不必重复增加。
- **最后定稿 Abstract**。保留单段结构，明确跨供体排名和缺失类型表达比较范围，说明比例改善最稳定。将 “Removing the shared projection” 修正为替换学习投影并跳过预训练，避免把收益直接归因于模型能识别参考可靠性。与 Introduction 和 Conclusion 同步后再完整编译、逐页检查。
- 不自动提交或对外发送。若新会话只做 Slides，保持正式报告及附件原样。
