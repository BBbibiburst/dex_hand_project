# 硕士论文 r4 候选稿源码

本目录为基于 r3 源码建立的独立修改副本。原始 r3 ZIP、原始 PDF 和原论文目录未覆盖。

## 编译

```bash
bash scripts/build.sh
```

`format_review_settings.tex` 优先使用作者 Windows 字体目录中的 Times New Roman、SimSun、SimHei 等字体；在缺少这些字体的Linux环境中回退到Liberation Serif和Noto CJK，以便生成预览。当前交付PDF是在Linux回退字体环境编译，最终提交前建议在作者本机字体环境重新编译。

## 重要新增文件

- `figures/r4_diagrams/`：图1-1、图3-1、图3-23和图4-2的可编辑SVG及PDF。
- `figures/annotation_R2/joint_tendon_geometry_corrected.pdf`：按RM75B MJCF关节锚点分组修正J1/J2、J3/J4、J5/J6和J7标注。
- `figures/annotation_R2/sampling_processes_corrected.pdf`：曲面采样策略图的术语中文化版本。
- `figures/annotation_R2/*_light.pdf`：从r3 PDF内嵌热图图像重映射为浅色背景的版本；响应像素和色标保持。原始sensor_tactile NPZ未包含在r3源码包中，因此尚未从原始数组重绘。
- `evidence/mjcf_joint_anchor_audit.csv/.md`：关节锚点坐标核验记录。
- `r4_51条批注逐条修改记录.docx`、`Codex_r4剩余核验任务.md`、`r4修改与编译审核报告.md`：逐项修改记录和剩余核验事项。

## 当前仍需核验

1. Natural Sim Root与第三章仿真任务的逐Root来源关系，需使用项目Manifest核验；当前图中采用虚线，未暗示逐Episode对应。
2. 若项目工作区存在原始sensor_tactile数组，应由数组重新绘制图2-16、图2-17。
3. 若四种曲面方法均保存共同拓扑和原始采样坐标，可补充测地距离与单元面积规则性指标；不可比时保留现有行列间距CV分析。
