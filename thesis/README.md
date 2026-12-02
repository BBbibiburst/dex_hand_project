# 硕士论文工程

当前最新版（2026-12-02）：《灵巧手仿真示教数据生成与触觉跨域重建方法研究》，124页。

## 最新交付

- [完整PDF](releases/innovation1_surface_arrays_2026-12-02/thesis_latest.pdf)
- [完整TeX源码包](releases/innovation1_surface_arrays_2026-12-02/thesis_source.zip)
- [版本说明与检查](releases/innovation1_surface_arrays_2026-12-02/RELEASE_NOTES.md)
- [最新版本清单](LATEST.json)

本版在已有论文基础上接入第二章2.5节曲面阵列生成对照实验。用户授权完成三处微调后冻结创新点一实验章节并推送；完整论文作为当前版本同步归档。其他研究点保持现状。

## 当前结构

1. 绪论。
2. 机器人仿真平台与触觉建模，2.2为“机器人模型与仿真环境搭建”。
3. 仿真示教数据生成与质量控制（合并原第三、四章）。
4. 触觉跨域重建与对抗优化（合并原第五、六章）。
5. 不编号“结论”，以及参考文献、声明和致谢。

主入口为thesis.tex。原章节文件、冻结历史及旧发行包保留；是否接入以主文件实际input/include关系为准，旧文件名ch05/ch06不代表当前显示章号。

## 编译

使用XeLaTeX、BibTeX和latexmk；本机构建脚本为scripts/build.sh。当前字体设置集中在format_review_settings.tex，使用宋体、黑体、楷体、仿宋与Times New Roman，并默认只读/mnt/c/Windows/Fonts/。其他机器应准备合法字体并调整ThesisFontPath。源码包不含Windows字体、本机TinyTeX、实验数据或模型权重。详见README_BUILD.md。

## 数据与结论口径

操作对象包括100个公开物体、56种截面/半径配置的程序化插销，对应100种孔座—插销配合变体。生产批次的101个资产标识与历史装配几何配置分列统计；总时长和成功时长分别记录。

指定SWD相对下降49.77%与完整迁移验收分开，原联合结果仍为2/11，负面实验及D50适用范围保留。正文、图表及证据索引可追溯，不以本次版本提交替代研究结果认证。
