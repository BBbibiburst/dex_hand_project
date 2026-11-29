# 实际TeXcount

命令：`./scripts/count_thesis_words.sh --files --output-dir thesis_audit/2026-11-29/collection_architecture_revision/wordcount`。

|文件|修改前|修改后|差值|
|---|---:|---:|---:|
|thesis/body/ch02_simulation_platform.tex|9494|10123|+629|
|thesis/body/ch04_multimodal_data.tex|7510|8384|+874|

实际接入正文总计：57951（原56440）。计数规则未改，图表标题及表格文字计入，公式不按字数加权。章节篇幅已增加，非沿用此前章节预算合格结论。原脚本规划匹配及旧PDF项有历史限制，当前PDF页数以本轮实际文件读取为准。
