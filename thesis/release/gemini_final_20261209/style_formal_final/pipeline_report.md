# ThesisStyleLint V8.1 一键流程报告

- 版本：8.1.0
- 状态：success
- 输入类型：source_zip
- 输出目录：`/home/zmy/dex_hand_project/outputs/thesis_final_review_20261209/style_formal_final`

## 执行步骤
- core_diagnostics：通过；日志：`logs/core_diagnostics.stdout.log` / `logs/core_diagnostics.stderr.log`
- editorial_workbench：通过；日志：`logs/editorial_workbench.stdout.log` / `logs/editorial_workbench.stderr.log`
- style_corpus_audit：通过；日志：`logs/style_corpus_audit.stdout.log` / `logs/style_corpus_audit.stderr.log`

## 范例库审计
- 新策略：30条；风格画像：10类；来源：8项
- 旧局部构式：39类、233条；相似模板候选：4对
- 本轮推荐覆盖profile：10类
- 同一小节相邻任务首选profile重复率：11.11%
- 推荐过滤：相对最佳候选分差≤4.0；每段最多3条

## 编辑任务概览
- 输入句子：1528
- 输入发现：489
- 段落数：394
- 编辑任务：19
- 节奏候选：20
- 策略推荐：53
- 覆盖风格画像：10
- 可选BGE重排：未启用

## 结果边界
- 本流程只生成诊断和编辑建议，不改写、不覆盖论文源文件。
- 策略数量、profile覆盖和句式统计不等于改写质量。
- 范例库实际收益需结合人工相关性、LLM采纳、事实保持和自然度反馈。
- 若某步骤失败，查看对应stderr日志；不要把未执行步骤标记为通过。