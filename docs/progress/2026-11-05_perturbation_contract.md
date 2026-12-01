# 扰动范围配置合同

本次将五任务已有位置、Yaw和目标偏移的采样范围接入配置。新增 `scene-perturbation-ranges-v1`，若显式提供合同，必须完整声明五任务及各自支持字段；拒绝未知任务、物理字段、缺失字段、反向区间、NaN、布尔值和超过原有硬上限的区间。

省略合同保持旧默认：位置±2mm、角度±0.5度。测试用同一个SeedSequence及原顺序手算旧采样，证明默认输出一致。没有更改物理参数、控制频率或成功/Strict阈值。

模板禁用的扰动字段继续为零。显式范围经标准化进入job payload，因此改变范围改变任务身份；worker复算seed/候选序号对应条件，拒绝payload中的偏移被改写。正式run/resume原有配置和执行合同冻结继续生效。

新增可运行配置：`configs/five_task_production_perturbation_example.json`，引用历史百资产候选库，使用独立数据根目录和控制目录。示例只是配置，不代表这些资产已在所有扰动下通过。

实际执行：

```sh
PYTHONPATH=. /home/zmy/miniconda3/envs/mujoco/bin/python -m pytest -q tests/test_production_conditions.py tests/test_production_templates.py tests/test_production_scheduler.py tests/test_production_preview.py tests/test_production_config.py tests/test_production_failures.py
PYTHONPATH=. timeout 30s /home/zmy/miniconda3/envs/mujoco/bin/python apps/five_task_production.py dry-run --config configs/five_task_production_perturbation_example.json
```

结果：43 passed，相关Ruff通过。实际dry-run成功返回 `lift_sugar_cd143b0289ed7f4d4032`，包含完整范围合同和确定性条件，`jobs_persisted=0`、`simulation_started=false`。输出保存在 `outputs/five_task_perturbation_preview_2026-11-05.json`。

本次没有新增物理episode，未启动正式生产。更大扰动下的成功率未因配置支持而自动获得验证。
