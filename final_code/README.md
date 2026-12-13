# 复现代码

在 `D:\course_project` 下运行以下命令。脚本从所在目录定位项目。表达矩阵和数据清单从项目数据目录读取，模型权重从 [model](model) 读取。

| 目录 | 内容 |
| --- | --- |
| [preparation](preparation) | 单细胞导出和归一化、细胞型合并、marker 筛选、模拟 bulk、跨供体扩展和数据划分。 |
| [deconvolution](deconvolution) | NMF、谱配对、Alternating Solver、图中的六种 Attention 配置，以及噪声和外部组织评估。 |
| [model](model) | 六种 Attention 配置的冻结权重，以及训练入口使用的基础模型和初始化权重。 |
| [external_methods](external_methods) | Dual Simplex、CDSeqR、PREDE、MuSiC、DWLS、BayesPrism、SECRET、EPIC 的运行和计分代码。 |
| [plot](plot) | `final_figure` 中七张最终图的绘图代码、数值输入和输入导出程序。 |

## 重画全部最终图

用 `foundation` 环境运行。绘图读取 [plot/inputs](plot/inputs) 下保存的 RMSE 矩阵、逐 bulk 比例误差、逐谱表达误差、噪声汇总和 ACC 指标。重新导出输入时则读取项目中的测试批次、已有评价文件和模型权重。

```powershell
python -m final_code.plot.render --output .\reproduced_figures
python -m final_code.plot.export_inputs
```

省略 `--output` 时，`render` 写入项目的 `final_figure`。PNG 原名、尺寸、轴刻度和配色随代码保存。用于逐像素验证的绘图环境为 Python 3.11、Matplotlib 3.10.0、NumPy 1.26.4、pandas 3.0.6 和 SciPy 1.17.1。

## 数据准备

单细胞和 NMF 步骤使用 `deconv` 环境，含 h5py、Numba、SciPy、scikit-learn 和 umap-learn。原始图谱是 `Tabula-Sapiens-v2/Tabula-Sapiens-v2-All-Cells.h5ad`。项目中的 `CELLxGENE` 为原始供体导出，`combined_CELLxGENE` 为合并后的供体数据。

```powershell
New-Item -ItemType Directory -Path .\rebuild -Force
python -m final_code.preparation.bulk_generation.generate_singleCell_marker_umap .\rebuild\cellxgene --workers 1
python -m final_code.preparation.bulk_generation.combine_celltype --source .\rebuild\cellxgene --output .\rebuild\combined
python -m final_code.preparation.bulk_generation.generate_bulk --combined-experiment --source .\rebuild\combined
python -m final_code.preparation.bulk_generation.generate_train_samples --source .\rebuild\combined --output .\rebuild\base --seed 302296534525055073693343428847432320571
python -m final_code.deconvolution.batch_pairing .\rebuild\base .\rebuild\paired
python -m final_code.preparation.split_dataset --sample-root .\rebuild\paired --output .\rebuild\base_splits
python -m final_code.preparation.bulk_generation.generate_overlap_cross_donor --source .\rebuild\combined --existing-sample .\rebuild\paired --existing-splits .\rebuild\base_splits --output .\rebuild\overlap
python -m final_code.preparation.assemble_corpus .\rebuild\paired .\rebuild\overlap\train_sample .\rebuild\corpus
python -m final_code.preparation.split_dataset --sample-root .\rebuild\corpus\train_sample --output .\rebuild\splits
```

项目已有的 `combined_CELLxGENE` 含基线 bulk 和比例，可直接作为生成批次的输入。图中 56 个测试批次的精确批次顺序来自现有 `train_sample/manifest.json` 和 `external_methods/cases.tsv`。合并规则由原始和合并后的条形码、细胞标签恢复，已核对 86 个组织/供体样本的标签顺序，其中六个 Blood 样本排除 erythrocyte。

外部组织的原始输入位于 `try_model/acc_bulk_experiment/original`。先排除指定的两种细胞，再生成 100 个干净 bulk，随后补齐到模型使用的 800 个 marker。

```powershell
python -m final_code.preparation.bulk_generation.run_acc_filtered_bulk --output .\rebuild\acc
python -m final_code.preparation.bulk_generation.prepare_acc_e1d0 --source .\rebuild\acc --output .\rebuild\acc_e1d0
```

## 分解和 Attention 评估

`deconvolution/NMF` 保存分解与配对实现。`batch_pairing` 先用参考谱生成输入配对，再用真值谱生成独立评分配对。`replay_solver` 使用参考方差、惩罚系数 0.005 和 1,000 次迭代上限。矩阵输出使用 `train_bulk` 和 `train_sample` 中的 800 基因、100 bulk 测试批次。

```powershell
python -m final_code.deconvolution.replay_solver .\rebuild\solver
python -m final_code.deconvolution.predict E1D0 .\train_sample\Pancreas\TSP9\with_noise\masked .\train_bulk\Pancreas\TSP9\with_noise\masked\bulk.txt .\rebuild\e1d0.npz
python -m final_code.deconvolution.compare_e1d0 --output .\rebuild\acc_results
```

Attention 推理、训练和评分使用含 PyTorch 的 `foundation` 环境。默认加载 [model](model) 中的以下权重。

| 配置 | 权重 |
| --- | --- |
| E1D0、E1D1、E2D0、E2D1 | `model/L_<配置>.pt` |
| Single-cell input | `model/single_cell_input.pt` |
| Bulk input | `model/bulk_input.pt` |
| 基础模型 | `model/final_base_model.pt` |
| 初始化权重 | `model/initialized_base_model.pt` |

推理入口支持上述六种配置，名字分别为 `E1D0`、`E1D1`、`E2D0`、`E2D1`、`single-cell`、`bulk`。单细胞配置的 `--cells` 接收参考列顺序下的 `参考类型 × 10 × 800` 数组。用 `deconv` 环境生成这份数组，然后切回 `foundation` 计算模型结果。

```powershell
python -m final_code.deconvolution.models.cell_data --cases .\try_model\external_methods\cases.tsv --cache .\rebuild\tokens
python -m final_code.deconvolution.score_attention_inputs .\rebuild\tokens .\rebuild\input_model_scores.json
```

`models/train.py`、`models/train_cells.py`、`models/train_base_initializations.py` 和 `models/encoder_bulk/train_variants.py` 保留训练实现。成图使用表中的冻结权重。噪声评估依次运行 `deconvolution.noise_experiment.nmf_stress` 和 `deconvolution.noise_experiment.e1d0_stress`，前者用 `deconv`，后者用 `foundation`。可将环境变量 `COURSE_DECONV_PYTHON` 指向 `deconv` 的 Python，并把 `--nmf-results` 指向前一步结果目录。直接核对已完成的噪声图时可读取 `try_model/noise_experiment/e1d0_summary.csv`。

## 对比方法

使用项目现有的 `cellxgene-r` 和 `try_model/external_methods/R-library`。版本为 DualSimplex 1.2、CDSeq 1.0.9、PREDE 1.2.1、MuSiC 1.0.0、DWLS 0.1.0、BayesPrism 2.2.3、SECRET 0.0.0.9000 和 EPIC 1.1.7。BayesPrism 的 Gibbs 编译实现源码在 `external_methods/additional/prism_gibbs.cpp`，命令默认加载项目留存的编译 DLL。包的源文件和运行包装位于 `external_methods`。若 `Rscript` 未加入 PATH，传入其路径。

```powershell
python -m final_code.external_methods.run_benchmarks --rscript <Rscript.exe路径> --deconv-python <deconv的python.exe路径>
python -m final_code.external_methods.score_unknown_type --experiment .\final_code\external_methods --solver-cache .\rebuild\solver
```

外部方法的预测与汇总写入 `final_code/external_methods`。汇总沿用冻结的内部方法成绩，单未知细胞型评分使用提供的求解器结果与 Attention 权重。要从新汇总重新导出图输入，给 `plot.export_inputs` 传入 `--benchmark`、`--unknown-scores`、`--noise-summary` 和 `--external-tissue`。各参数的默认值用 `--help` 查看。

## 已核对的结果

从项目结果重新导出数值后，七张 PNG 与 `final_figure` 中的图片逐像素相同。复算了一个测试批次的 NMF、配对和 Alternating Solver，核对了同一批次的单细胞与 bulk 输入模型得分，以及 19 个跨供体批次的单未知型得分。ACC 的 100 个干净 bulk、800 基因输入和 800 条合并评估记录与已有结果相符。八个外部方法均在正式测试批次 T001 上通过运行检查。全量原始图谱重建和模型重训未在这次整理时执行。
