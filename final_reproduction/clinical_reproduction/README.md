# 临床队列预测实验

本目录复现 TCGA-COAD 的 MSI 分类、TCGA-BRCA 的分子亚型分类，以及 TCGA-SKCM 的生存预测图。参考谱分别来自 GSE132465、GSE176078 和 GSE72056。`heldout_clinical_classification` 保存各折样本划分、实际使用的 bulk 矩阵、参考谱、NMF 结果和细胞比例；临床标签包含在对应 case 及 `prepared` 目录中。`small_clinical_models` 保存五折预测和图。

在复现项目根目录使用 `environment-foundation.yml` 创建并激活环境，然后运行：

```powershell
python clinical_reproduction/run_clinical.py
```

默认使用保存的折外预测重绘两张图。以下命令可从保存的 NMF 和参考谱重新计算比例，再训练小模型并绘图：

```powershell
python clinical_reproduction/run_clinical.py --predict --train
```

如需在各折训练样本上重新拟合 NMF、进行参考谱配对，然后计算比例、训练小模型和绘图：

```powershell
python clinical_reproduction/run_clinical.py --refit-nmf --train
```

计算会更新本目录中对应的中间文件；请先备份需要保留的结果。E1D0 权重使用项目 `model/L_E1D0.pt`。小模型使用全部 NMF component 的比例，训练和评估按患者五折划分；SKCM 模型处理生存删失，并按折外预测的十年限制平均生存时间中位数分组。
