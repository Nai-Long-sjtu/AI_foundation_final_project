# 课程报告

在 report_writing 目录中运行以下 PowerShell 命令，输出为 build/main.pdf。

    latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex

- main.tex 是合稿入口。preamble.tex 管理宏包和课程报告的署名格式。
- sections/ 下每个文件自带章节标题，摘要使用 abstract 环境。空文件仅有注释，章节编号会随合稿自动更新。
- figures/ 与 tables/ 按章节存放正式素材，正文路径以 report_writing 为基准。
- 正式文献统一维护在 references.bib，正文用 \citep{键名} 或 \citet{键名} 引用。latexmk 自动调用 BibTeX，按首次引用次序编号。附录按需启用。
- incoming/experiments/v1/ 收实验稿，incoming/other_sections/v1/ 收其他章节。原文件夹或 ZIP 均可。新版使用同级 v2、v3 等目录。收稿文件默认仅保留在本机。
- archive/original_template/ 保存原工程，archive/figure_revision/ 保存本次采用的修订稿。旧编译产物位于 build/legacy/。
- review/ 记录合稿与核对进度。发布前只提取正式源文件和引用的素材。
