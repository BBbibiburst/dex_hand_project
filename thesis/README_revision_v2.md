# 论文修订版 V2 源码

## 编译
在安装完整 TeX Live、XeLaTeX 和 BibTeX 的环境中执行：

```bash
latexmk -xelatex -interaction=nonstopmode -halt-on-error thesis.tex
```

若环境没有 `latexmk`，可按顺序执行：

```bash
xelatex -interaction=nonstopmode thesis.tex
bibtex thesis
xelatex -interaction=nonstopmode thesis.tex
xelatex -interaction=nonstopmode thesis.tex
```

## 字体
当前构建采用Noto Serif CJK SC（中文正文）、Noto Sans CJK SC（黑体风格标题）和TeX Gyre Termes X（Times风格西文）。若需与学校范例中的字体名称完全一致，可在 `thesis.tex` 中将：
- `Noto Serif CJK SC` 改为 `SimSun`
- `Noto Sans CJK SC` 改为 `SimHei`
- `TeXGyreTermesX` 改为 `Times New Roman`

同时确保编译机器已安装对应字体。模板类文件对缺失的TeX Gyre Heros/Cursor提供Liberation Sans/Mono回退。

## 注意
- `thesis.tex` 为主文件。
- `reference.bib` 为参考文献库。
- 图片和图表源文件均保留在 `figures/`。
- 附录A、B已按批注删除。
- 1000小时项目采集目标保留，最终累计时长和物体覆盖数据表留空，需待真实统计完成后填写。
