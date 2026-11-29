# 实际TeXcount

命令：`./scripts/count_thesis_words.sh --files --output-dir thesis_audit/2026-11-29/ch05_figures_objects_dataset/wordcount`。

|文件|本轮前|本轮后|
|---|---:|---:|
|thesis/body/ch03_grasp_demonstrations.tex|9190|10024|
|thesis/body/ch04_multimodal_data.tex|8384|9158|
|thesis/body/ch05_sections/section_5_5.tex|1424|1428|
|thesis/body/ch05_sections/section_5_4.tex|1437|1442|
|thesis/body/ch05_sections/section_5_6.tex|1648|1659|
|thesis/body/ch05_sections/section_5_3.tex|2129|2250|

实际接入正文聚合计数59730，修改前57951。标题和图表文字计入，公式不加权；规则未修改。逐文件计数与聚合解析分别保留，不手工调平。旧脚本规划匹配和旧PDF项不作为本轮目录/页数依据。
