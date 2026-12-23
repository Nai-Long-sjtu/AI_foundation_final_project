# 最终实验复现

临床队列分类与生存预测的代码、必要数据和运行方法见 [clinical_reproduction/README.md](clinical_reproduction/README.md)。

本目录包含初始供体划分、必要的单细胞衍生输入、完整的模型训练与评估代码。通过以下 Conda YAML 文件配置两个 Python 环境和 R 4.5.3（Windows x64）。R 对比方法及其依赖的已安装包位于 `assets/R-library`。Python 使用 CPU 版 PyTorch。

将整个目录复制到目标机器即可，数据和源码均从本目录读取。

在目录下创建三个虚拟环境。

```powershell
conda env create -f environment-foundation.yml
conda env create -f environment-deconv.yml
conda env create -f environment-r.yml
```

## 运行

创建上述 Conda 环境后，在目录下执行：

```powershell
python run.py all
```

也可以指定当前机器上的解释器，例如传入已有环境的 Python 和 Rscript 路径：

```powershell
python run.py all --foundation-python <Python路径> --deconv-python <Python路径> --rscript <Rscript路径>
```

阶段入口为 `prepare`、`train`、`numerical`、`figures`。训练可从最新保存点继续，数值方法会跳过已完成的拟合。`all` 在数据准备完成后并行运行模型训练及数值评估，再生成全部八张图和 `figure/figure_2_to_8_medians.csv` 中位数总表。如果使用目录内已训练的八种权重，可依次执行 `prepare`、`numerical`、`figures`。

数据准备阶段将同供体缺失细胞型、跨供体及跨供体缺失细胞型场景的原始加噪批次的高斯噪声标准差加倍，使其为 clean bulk RMS 的 1%–5%。共重新拟合 195 个批次，其中同供体缺失细胞型 86 个、跨供体场景合计 109 个。供体划分及无噪声批次沿用原始数据。

最终版本的六种注意力架构采用 800 维表达谱和 16 位尾部编码（2 位数据类型、14 位组分身份），Encoder 注意力分数不添加配对偏置或配对掩码。模型定义位于 `final_code/deconvolution/models/tail_encoding.py`。两个消融版本分别去除正交投影和冻结注意力。绘图入口使用当前权重重新计算神经模型的评价指标。

| 目录 | 内容 |
| --- | --- |
| `train_sample_splitted_balanced` | 原始 382/76/104 批供体划分 |
| `assets` | 固定随机流、每批单细胞参考 token、参考方差、marker 列表、ACC 输入矩阵和逐 bulk 真值、R 方法运行依赖 |
| `final` | 完整实验入口及数据准备、模型训练和评估流程 |
| `final_code` | 模型、NMF、配对、求解器、对比方法、评分和绘图实现 |
| `dataset` | 运行时生成的高噪声数据集 |
| `model` | 八种模型训练完成后的权重，亦可重新训练生成 |
| `results` | 运行时保存的训练记录、实验结果 |
| `figure` | 运行时生成的八张图 |
| `plot_inputs` | 运行时保存的绘图数值输入 |

由于单细胞数据过大，不便直接上传，因此进上传了方法运行所必须的数据特征。
