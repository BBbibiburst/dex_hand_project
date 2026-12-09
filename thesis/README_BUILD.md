# 当前论文源码编译

主入口为thesis.tex，当前最新版为2026-12-09的r4最终整合版，137页；完整PDF及源码包位于release/r4_final_20261209/。使用XeLaTeX、BibTeX和latexmk；依赖与原hithesis工程一致。

## 字体

format_review_settings.tex默认只读/mnt/c/Windows/Fonts/。需要合法取得的simsun.ttc、simhei.ttf、simkai.ttf、simfang.ttf、times.ttf、timesbd.ttf、timesi.ttf、timesbi.ttf及consola.ttf。字体不随源码包分发。其他系统请修改ThesisFontPath为本机字体目录，注意保留末尾斜线。

## 编译

本机工程可执行bash scripts/build.sh。解压源码包后，确保编译工具在PATH，在thesis目录执行：

```bash
mkdir -p build/body/ch02_sections build/body/ch03_sections build/body/ch05_sections build/body/ch06_sections build/body/ch07_sections build/front build/back
latexmk -norc -r latexmkrc -r latexmk.projectrc -pdf -halt-on-error -outdir=build thesis.tex
```

源码包不含字体、本机TinyTeX、数据集、模型权重和编译缓存。历史未接入章节继续保存在Git，当前接入关系以thesis.tex为准。
