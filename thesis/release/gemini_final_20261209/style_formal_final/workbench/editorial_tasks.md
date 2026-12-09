# V8.1 大模型论文编辑任务包

你是中文理工科硕士学位论文的学术编辑。任务不是规避AIGC检测，也不是机械套用句式，而是帮助作者把真实研究内容写得准确、自然、有层次。

【核心编辑目标】
1. 以完整段落为单位修改。先判断检测问题是否成立；如果原文已经自然、准确，明确建议保留，不为改而改。
2. 句长变化和句式骨架变化是积极的编辑目标。若段落连续多句长度接近、句首/主语重复或论证骨架同质，应主动考虑重新分配信息：可以合并承载同一逻辑的短句，也可以拆开多层嵌套的长句；可以改变主语、语序、信息焦点和分句关系，并可连同前后文一起调整。
3. 不要把“多样性”理解为故意制造长短句交替、倒装、被动句或口水话。句式变化必须服务于论证层次、信息重点和阅读节奏；不要为了指标添加废话。
4. 对防御性表达，区分重复免责、必要技术否定、客观负结果和范围限定。可以把重复限制集中到更合适的位置，但不得删除真实负结果、技术排除或适用条件。
5. 对实验报告式表达，优先把“做了什么/保存了什么/运行了什么”转成“研究对象—设计依据—处理机制—观察结果”的学术叙述；必要复现信息仍应保留。
6. 对数据和结论，说明已有证据支持什么，不把相关写成因果，不把目的写成成果，不把局部结果扩大为普遍结论。
7. 范例库只提供可迁移的论证组织策略和原创槽位模板，不是需要照抄的范文。忽略不适合当前段落的策略；避免相邻段落连续采用同一种 profile、句首和段落结构。

【事实保护】
保留数值及其对象、正负号、单位、公式、变量、缩写、术语、引用、图表引用、实验对象、数据划分、操作时序、主张强度、否定极性、条件范围和真实负结果。保护清单是程序提取的候选锚点，需结合原文逐项核对；相同数字集合不代表语义保持。不能新增无来源的观察、异常、误差、因果、显著性或性能提升。

【输出要求】
对每个任务：
A. 先给“修改判断”：需要修改/局部修改/建议保留，并说明检测信号是否成立。
B. 给出一版完整段落改写稿；如有两条真正不同且都合理的组织路径，再给备选方案，不要堆砌近义句。
C. 说明采用的组织策略，例如结果先行、约束驱动、主语转换、条件前置、机制解释、权衡分析或长短句重新分配。
D. 列出已保留的关键事实、否定和范围条件。
E. 标出需要作者核实的语义风险及前后文衔接调整。
不要直接修改或覆盖源文件；由作者审阅后决定是否替换。

任务数：19；范例策略：30；风格画像：10；来源：8。

## 1. 8bc2d5f3223c8c3c · body/ch01_introduction.tex:14–14
章节：绪论 / 欠驱动灵巧手多指操作的研究背景（introduction）
段落功能候选：state_objective_and_contribution
编辑目标：增加句法骨架和主语变化、改善长短句节奏、明确方法动机、输入输出和变量含义

**前文语境**
- 仿真到实机的应用仍需处理模型误差\cite{tobin2017randomization}。
- 仿真抓取的几何评价与机器人执行可行性属于不同环节；已有研究将候选获取与可达性筛选区分开来\cite{bohg2014grasp}。

**待编辑完整段落（原始 TeX）**
本研究依托灵巧手触觉数据增强合作项目。
项目面向多源操作数据，构建由实机采集、仿真生成和触觉手套采集组成的协同体系：实机采集空间部署机器人与目标物体，仿真环境配置机器人模型和场景生成模块，触觉手套采集空间结合可穿戴式触觉手套与动作捕捉系统记录人手操作。
项目通过人手—灵巧手结构映射、物理参数修正和域适应学习，建立实机操作、类人动作与仿真场景之间的数据联系，形成兼顾物理真实性、类人操作特征和场景多样性的数据增强资源。
本文聚焦其中与本研究直接相关的仿真示教生成和触觉跨域重建环节，不涉及完整三源体系的实机与手套采集实现。

**后文语境**
- 仿真资产与实验室机器人配置相对应，采用RM75B机械臂与六驱动欠驱动灵巧手模型。
- 模型依据设备型号、手部关节拓扑和名义安装关系组织；触觉感知区域参照手部指节、指尖和手掌的布局设置，单元位置、朝向及通道索引由皮肤网格计算。

**节奏与结构画像**
{
  "sentence_count": 4,
  "lengths_han": [
    18,
    100,
    75,
    49
  ],
  "mean_han": 60.5,
  "sd_han": 30.45,
  "cv_han": 0.5033,
  "min_han": 18,
  "max_han": 100,
  "p25_han": 41.25,
  "median_han": 62.0,
  "p75_han": 81.25,
  "adjacent_length_delta_mean": 44.33,
  "short_sentence_count": 1,
  "long_sentence_count": 1,
  "short_run_count": 0,
  "clause_counts": [
    1,
    4,
    3,
    2
  ],
  "long_sentence_outliers": [
    {
      "sentence_id": 22,
      "han": 100,
      "clause_count": 4,
      "text": "项目面向多源操作数据，构建由实机采集、仿真生成和触觉手套采集组成的协同体系：实机采集空间部署机器人与目标物体，仿真环境配置机器人模型和场景生成模块，触觉手套采集空间结合可穿戴式触觉手套与动作捕捉系统记录人手操作。"
    }
  ],
  "frame_coverage": 0.75,
  "frame_counts": {
    "组成": 1,
    "手段目的": 1,
    "自指方法": 1
  },
  "frame_top_share": 0.3333,
  "frame_normalized_entropy": 1.0,
  "repeated_openings": {},
  "rhythm_signals": [],
  "rhythm_uniformity_candidate": false,
  "technical_parameter_or_list_paragraph": false,
  "interpretation": "节奏统计仅用于定位候选段落；CV、熵和句长均不存在适用于所有章节的理想值。"
}

**检测证据**
- #None [review] V81_LONG_SENTENCE_OUTLIER：100个汉字，4个标点分句，明显长于段内中位数；检查多层并列、嵌套条件和指代关系；可拆分为事实句与解释句，或将条件前置。若长句承载不可分割的定义/推导，可保留。

**事实保护锚点**
```json
{
  "numbers_with_units": [],
  "formulas": [],
  "citations": [],
  "references": [],
  "labels": [],
  "negative_or_exclusion_phrases": [],
  "scope_conditions": [],
  "causal_relations": [],
  "claim_qualifiers": [],
  "result_polarity_terms": [],
  "acronyms": [],
  "technical_terms": [
    {
      "kind": "technical_term",
      "value": "触觉跨域重建",
      "start": 232,
      "end": 238
    },
    {
      "kind": "technical_term",
      "value": "域适应",
      "start": 149,
      "end": 152
    }
  ],
  "source_sentence_ids": [
    21,
    22,
    23,
    24
  ],
  "warnings": [
    "上述锚点是正则/词典提取候选，不是完整的事实语义表示。",
    "数字集合一致不代表数值与对象、单位、正负方向和比较关系保持一致。",
    "否定、条件、因果和限定词必须连同其作用对象一起核对。"
  ]
}
```

**范例库推荐策略（2—3条，按章节/语步过滤并做多样性重排）**
- **递进收束型 / INTRO_OBJECTIVE_AFTER_GAP**：在问题论证完成后自然提出本文工作
  - 论证路径：前述约束/缺口 → 本文研究目标 → 方法核心动作 → 预期验证对象
  - 节奏建议：两句即可完成目标与验证范围，不额外堆叠意义套话
  - 句法选择：本文作主语；目标前置；方法名后置
  - 原创槽位模板：针对上述【具体问题】，本文研究【目标】，并设计【方法/框架】以实现【可检验功能】。相关效果通过【实验对象/任务】进行评价。
  - 适用：引言结尾；章节研究目标说明
  - 避免：研究目标尚未由正文实验覆盖
  - 事实约束：不将计划工作写成已完成成果
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CN_INFO_CONTROL_2024_SLIP, CAS_THESIS_GUIDELINE（抽象策略，不是原文摘录）
- **约束驱动型 / INTRO_TASK_CONSTRAINT_GAP**：从实际任务约束推导研究问题
  - 论证路径：任务目标 → 现有信息/硬件/计算条件 → 约束造成的具体困难 → 研究问题
  - 节奏建议：中长句说明任务与约束，短句明确研究问题
  - 句法选择：任务作主语；条件前置；以约束为主语解释影响
  - 原创槽位模板：【任务】要求系统同时获得【信息/能力A】与【信息/能力B】。但在【具体条件】下，【现有方案】受到【可核实约束】影响，难以直接完成【目标】。
  - 适用：传感器能力有限；模型输入不完整；仿真/实机条件存在差异
  - 避免：约束只是猜测；将局部困难扩大成整个领域空白
  - 事实约束：明确约束来源；不夸大现有方法不足
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CN_INFO_CONTROL_2024_SLIP（抽象策略，不是原文摘录）
- **比较综合型 / INTRO_PRIOR_WORK_BY_FUNCTION**：按研究问题或技术功能归纳文献，而非逐篇报菜名
  - 论证路径：先界定研究子问题 → 将已有工作按技术路线分组 → 比较各组解决的问题 → 引出仍未覆盖的条件
  - 节奏建议：总括句后接两句有差异的说明，避免连续‘某某提出’
  - 句法选择：方法路线作主语；功能对照句；研究对象前置
  - 原创槽位模板：围绕【子问题】，已有研究主要从【路线A】和【路线B】展开。前者侧重【功能/信息】，后者则利用【不同机制】处理【问题】；两类方法在【适用条件或输入要求】上有所区别。
  - 适用：相关工作较多且能合理分类；需要说明研究路线差异
  - 避免：文献不足以支持分类；只为追求句式变化而合并不同方法
  - 事实约束：每项归纳可追溯到引用文献；保留关键方法归属
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CN_INFO_CONTROL_2024_SLIP（抽象策略，不是原文摘录）

**旧版局部句式构式参考（精选，不是自动替换）**
- 主位推进与跨句衔接：保义条件：只沿真实技术关系推进；不可仅靠实体共现推断关系，指代必须唯一。；衔接：核对旧信息与新信息，必要时恢复明确名称或保留主题恒定。
  - 恒定主位：【同一技术对象】的【新增属性】为【事实】。
  - 线性推进：【前句输出】经【已有处理】得到【后续对象】。
- 平行分句的关系化组织：保义条件：并列不是错误；保持每项对应关系、并行/顺序和共同条件，不得擅自连接成流水线。；衔接：仅当原文存在依赖时采用输入输出链；否则按对象归类或保留平行。
  - 模块分工：【模块A】处理【对象A】；【模块B】承担【任务B】。
  - 共同功能：【对象集合】共同承担【已知功能】，各自处理【逐项对象】。

**来源说明**
- CAS_THESIS_GUIDELINE：中国科学院大学研究生学位论文撰写规范指导意见（Institutional thesis guideline，2021；public_guideline_reviewed）https://www.las.cas.cn/yjsjy2021/pyyxw/xwglgd2021/202112/t20211229_6329144.html
- CN_INFO_CONTROL_2024_SLIP：基于注意力机制和视触融合的机器人抓取滑动检测（信息与控制，2024；full_text_pdf_reviewed）https://xk.sia.cn/cn/article/pdf/preview/10.13976/j.cnki.xk.2023.2598.pdf
- CN_ROBOT_2021_STABLE_GRASP：基于视觉感知和触觉先验知识学习的机器人稳定抓取（机器人，2021；full_text_pdf_reviewed）https://robot.sia.cn/cn/article/pdf/preview/10.13973/j.cnki.robot.200040.pdf

---

## 2. abaffca99398fa3e · body/ch01_introduction.tex:75–75
章节：绪论 / 非配对条件下的触觉跨域重建研究（related_work）
段落功能候选：compare_method_families
编辑目标：增加句法骨架和主语变化、改善长短句节奏、明确方法动机、输入输出和变量含义

**前文语境**
- Jing等提出自适应相关注意与任务约束网络（Adaptively Correlation-Attentive and Task-Related Network，ACTNet），以对抗训练转换仿真图像，并用触觉分类目标约束生成结果，在真实触觉图像上检验分类表现\cite{azulay2024sightgan,jing2023actnet}。
- 与力场策略学习及光学图像转换不同，本研究以按既定通道和帧序排列的标量触觉窗口为重建对象，考察完整输出的分布、区域结构与输入依赖。

**待编辑完整段落（原始 TeX）**
与本文方法较为接近的是Narang等针对BioTac传感器开展的研究。
他们建立三维有限元接触模型，分别以变分自编码器（Variational Autoencoder，VAE）学习仿真形变和真实电信号的潜表示，再利用有限的配对监督训练潜空间投影，实现两类观测之间的转换\cite{narang2021latentprojections}。
该方法分别表示复杂物理形变与传感器电响应，再由监督映射连接独立潜空间。
近期的TactSpace进一步使用模态专属编码器，将仿真穿透深度、有限元Taxel应力和真实电容信号映射到共享潜空间，并结合对比对齐与跨模态重建评价形状识别、力预测和几何重建；瓶颈潜变量重建（Sim2Real via Bottlenecked Latent Reconstruction，SBLR）则于2026年提出以仿真原生触觉代理为源域，通过非配对随机探测和近邻伪配对训练Rectified-Flow转换网络，将真实传感器潜表示对齐到仿真代理表示\cite{joarder2026tactspace,yang2026sblr}。
这些工作将触觉迁移从原始信号拟合扩展到跨模态潜表示和任务迁移，但其传感器类型、输入表示及下游目标与本文的712维完整窗口重建不同。
本文面向六驱动欠驱动灵巧手的712维处理后标量响应学习两域表示及潜变量映射。
仿真观测由MuJoCo原生touch和处理链生成，真实观测取自既有实机记录；物理探针则在真实统计先验引导下构造训练监督。
由此引出的研究问题包括统计伪配对的构造、映射对自然任务仿真输入的适用性，以及完整触觉窗口的分布与结构评价。

**后文语境**
- 探针接触依据真实训练集（Real Train）的高斯混合模型（Gaussian Mixture Model，GMM）及局部感知区域（Patch，即手部曲面上布置离散触觉单元的连续区域）的响应统计设置，所得探针数据构成统计伪配对仿真数据（Paired Sim）。
- 两域的触觉表示独立学习，随后以门控循环单元（Gated Recurrent Unit，GRU）映射网络连接潜空间。

**节奏与结构画像**
{
  "sentence_count": 8,
  "lengths_han": [
    22,
    66,
    33,
    132,
    59,
    34,
    46,
    50
  ],
  "mean_han": 55.25,
  "sd_han": 31.99,
  "cv_han": 0.579,
  "min_han": 22,
  "max_han": 132,
  "p25_han": 33.75,
  "median_han": 48.0,
  "p75_han": 60.75,
  "adjacent_length_delta_mean": 41.43,
  "short_sentence_count": 0,
  "long_sentence_count": 1,
  "short_run_count": 0,
  "clause_counts": [
    1,
    5,
    2,
    7,
    2,
    1,
    3,
    2
  ],
  "long_sentence_outliers": [
    {
      "sentence_id": 172,
      "han": 132,
      "clause_count": 7,
      "text": "近期的TactSpace进一步使用模态专属编码器，将仿真穿透深度、有限元Taxel应力和真实电容信号映射到共享潜空间，并结合对比对齐与跨模态重建评价形状识别、力预测和几何重建；瓶颈潜变量重建（Sim2RealviaBottleneckedLatentReconstruction，SBLR）则于2026年提出以仿真原生触觉代理为源域，通过非配对随机探测和近邻伪配对训练Rectified-Flow转换网络，将真实传感器潜表示对齐到仿真代理表示。"
    }
  ],
  "frame_coverage": 0.875,
  "frame_counts": {
    "属性判断": 1,
    "手段目的": 1,
    "并列": 1,
    "转换关系": 1,
    "转折": 1,
    "受动结构": 1,
    "因果": 1
  },
  "frame_top_share": 0.1429,
  "frame_normalized_entropy": 1.0,
  "repeated_openings": {},
  "rhythm_signals": [],
  "rhythm_uniformity_candidate": false,
  "technical_parameter_or_list_paragraph": false,
  "interpretation": "节奏统计仅用于定位候选段落；CV、熵和句长均不存在适用于所有章节的理想值。"
}

**检测证据**
- #None [review] V81_LONG_SENTENCE_OUTLIER：132个汉字，7个标点分句，明显长于段内中位数；检查多层并列、嵌套条件和指代关系；可拆分为事实句与解释句，或将条件前置。若长句承载不可分割的定义/推导，可保留。

**事实保护锚点**
```json
{
  "numbers_with_units": [
    {
      "kind": "number",
      "value": "2026",
      "start": 357,
      "end": 361
    },
    {
      "kind": "number",
      "value": "712维",
      "start": 525,
      "end": 529
    },
    {
      "kind": "number",
      "value": "712维",
      "start": 553,
      "end": 557
    }
  ],
  "formulas": [],
  "citations": [
    {
      "kind": "citation",
      "value": "\\cite{narang2021latentprojections}",
      "start": 134,
      "end": 168
    },
    {
      "kind": "citation",
      "value": "\\cite{joarder2026tactspace,yang2026sblr}",
      "start": 431,
      "end": 471
    }
  ],
  "references": [],
  "labels": [],
  "negative_or_exclusion_phrases": [],
  "scope_conditions": [],
  "causal_relations": [],
  "claim_qualifiers": [],
  "result_polarity_terms": [],
  "acronyms": [
    {
      "kind": "acronym",
      "value": "VariationalAutoencoder",
      "start": 60,
      "end": 82
    },
    {
      "kind": "acronym",
      "value": "VAE",
      "start": 83,
      "end": 86
    },
    {
      "kind": "acronym",
      "value": "Sim2RealviaBottleneckedLatentReconstruction",
      "start": 267,
      "end": 310
    },
    {
      "kind": "acronym",
      "value": "SBLR",
      "start": 311,
      "end": 315
    }
  ],
  "technical_terms": [
    {
      "kind": "technical_term",
      "value": "欠驱动灵巧手",
      "start": 467,
      "end": 473
    },
    {
      "kind": "technical_term",
      "value": "潜变量映射",
      "start": 492,
      "end": 497
    },
    {
      "kind": "technical_term",
      "value": "伪配对",
      "start": 350,
      "end": 353
    },
    {
      "kind": "technical_term",
      "value": "伪配对",
      "start": 573,
      "end": 576
    }
  ],
  "source_sentence_ids": [
    169,
    170,
    171,
    172,
    173,
    174,
    175,
    176
  ],
  "warnings": [
    "上述锚点是正则/词典提取候选，不是完整的事实语义表示。",
    "数字集合一致不代表数值与对象、单位、正负方向和比较关系保持一致。",
    "否定、条件、因果和限定词必须连同其作用对象一起核对。"
  ]
}
```

**范例库推荐策略（2—3条，按章节/语步过滤并做多样性重排）**
- **比较综合型 / RELATED_WORK_METHOD_CONTRAST**：突出方法间输入、机制和能力差异
  - 论证路径：共同目标 → 方法A关键机制 → 方法B关键机制 → 对本文任务的差异意义
  - 节奏建议：并列但不机械对称，第二分句可改变主语或信息顺序
  - 句法选择：方法作主语；共同目标前置；差异维度作句尾焦点
  - 原创槽位模板：两类方法均面向【共同任务】，但处理路径不同：【方法A】利用【机制A】获得【结果A】；【方法B】则通过【机制B】处理【问题B】。这一差异主要体现在【输入/约束/评价维度】。
  - 适用：比较相近但不等价的方法
  - 避免：不同论文实验条件不可直接比较
  - 事实约束：不把文献原始指标混成同一排名；说明比较依据
  - 来源标识：CN_INFO_CONTROL_2024_SLIP, CN_ROBOT_2021_STABLE_GRASP（抽象策略，不是原文摘录）
- **分类综述型 / RELATED_WORK_TAXONOMY**：按传感、算法、任务或评价维度组织综述
  - 论证路径：确定分类轴 → 给出类别 → 逐类说明代表性特征 → 总结类别间联系与差异
  - 节奏建议：分类句较短，类别说明句长短交替
  - 句法选择：分类维度前置；类别作主语；对照结构
  - 原创槽位模板：从【分类维度】看，相关方法可归纳为【类别A】、【类别B】和【类别C】。各类方法分别侧重【差异化目标】，其适用范围与数据要求也不相同。
  - 适用：综述章节；多种方法确实存在稳定分类依据
  - 避免：类别之间交叉严重；分类只是罗列名称
  - 事实约束：分类标准前后一致；不制造虚假的互斥关系
  - 来源标识：CJIG_2026_DEXTEROUS_HAND_SURVEY, MANCHESTER_PHRASEBANK（抽象策略，不是原文摘录）

**旧版局部句式构式参考（精选，不是自动替换）**
- 因果与动机关系：保义条件：相关性不等于因果；设计动机不等于已证明原因；保留原推论强度。；衔接：依据前句是否为条件、证据还是原因选择结构。
  - 原因前置：由于【已知原因】，【结果】。
  - 结果前置：【现象】源于【已有证据支持的原因】。
- 转折、对比与权衡：保义条件：保留对照对象、比较指标及结论方向；没有权衡事实时不补造。；衔接：与前文共用参照时直接承接；转折保留真正差异。
  - 让步：尽管【事实A】，【事实B】仍然成立。
  - 双指标权衡：【指标A】改善的同时，【指标B】呈现【变化】。

**来源说明**
- CJIG_2026_DEXTEROUS_HAND_SURVEY：机器人灵巧手：迈向通用操作的关键技术（中国图象图形学报，2026；abstract_and_issue_metadata_reviewed）https://cjig.cn/zh/issue/2026/6/
- CN_INFO_CONTROL_2024_SLIP：基于注意力机制和视触融合的机器人抓取滑动检测（信息与控制，2024；full_text_pdf_reviewed）https://xk.sia.cn/cn/article/pdf/preview/10.13976/j.cnki.xk.2023.2598.pdf
- CN_ROBOT_2021_STABLE_GRASP：基于视觉感知和触觉先验知识学习的机器人稳定抓取（机器人，2021；full_text_pdf_reviewed）https://robot.sia.cn/cn/article/pdf/preview/10.13973/j.cnki.robot.200040.pdf
- MANCHESTER_PHRASEBANK：Academic Phrasebank（University of Manchester resource，2023；public_resource_reviewed）https://www.phrasebank.manchester.ac.uk/

---

## 3. eae4d373b9466c1f · body/ch01_introduction.tex:83–83
章节：绪论 / 非配对条件下的触觉跨域重建研究（related_work）
段落功能候选：synthesize_prior_work
编辑目标：增加句法骨架和主语变化、改善长短句节奏

**前文语境**
- 潜状态经显式Euler积分更新，模型以统计伪配对初始化，训练涉及对抗、输入保持及修正场约束。
- 这一训练目标与积分形式针对触觉任务设计，区别于标准Flow Matching及Rectified Flow的直接复现。

**待编辑完整段落（原始 TeX）**
现有研究分别为抓取候选优化、示教数据组织、触觉仿真和跨域映射提供了方法基础，但在欠驱动灵巧手上的可执行轨迹生成、来源可追溯的多模态数据组织，以及完整触觉窗口的跨域重建方面，仍需结合具体机构和观测定义开展系统研究。
本文围绕上述问题组织后续研究，并分别从机器人执行、数据质量和触觉重建三个层面开展验证。

**后文语境**
- 小节结尾或无可用后文

**节奏与结构画像**
{
  "sentence_count": 2,
  "lengths_han": [
    99,
    40
  ],
  "mean_han": 69.5,
  "sd_han": 29.5,
  "cv_han": 0.4245,
  "min_han": 40,
  "max_han": 99,
  "p25_han": 54.75,
  "median_han": 69.5,
  "p75_han": 84.25,
  "adjacent_length_delta_mean": 59,
  "short_sentence_count": 0,
  "long_sentence_count": 1,
  "short_run_count": 0,
  "clause_counts": [
    4,
    2
  ],
  "long_sentence_outliers": [
    {
      "sentence_id": 201,
      "han": 99,
      "clause_count": 4,
      "text": "现有研究分别为抓取候选优化、示教数据组织、触觉仿真和跨域映射提供了方法基础，但在欠驱动灵巧手上的可执行轨迹生成、来源可追溯的多模态数据组织，以及完整触觉窗口的跨域重建方面，仍需结合具体机构和观测定义开展系统研究。"
    }
  ],
  "frame_coverage": 1.0,
  "frame_counts": {
    "并列": 2
  },
  "frame_top_share": 1.0,
  "frame_normalized_entropy": 0.0,
  "repeated_openings": {},
  "rhythm_signals": [
    "已识别句式骨架集中"
  ],
  "rhythm_uniformity_candidate": false,
  "technical_parameter_or_list_paragraph": false,
  "interpretation": "节奏统计仅用于定位候选段落；CV、熵和句长均不存在适用于所有章节的理想值。"
}

**检测证据**
- #None [review] V81_LONG_SENTENCE_OUTLIER：99个汉字，4个标点分句，明显长于段内中位数；检查多层并列、嵌套条件和指代关系；可拆分为事实句与解释句，或将条件前置。若长句承载不可分割的定义/推导，可保留。

**事实保护锚点**
```json
{
  "numbers_with_units": [],
  "formulas": [],
  "citations": [],
  "references": [],
  "labels": [],
  "negative_or_exclusion_phrases": [],
  "scope_conditions": [],
  "causal_relations": [],
  "claim_qualifiers": [
    {
      "kind": "qualifier",
      "value": "仍需",
      "start": 86,
      "end": 88
    }
  ],
  "result_polarity_terms": [],
  "acronyms": [],
  "technical_terms": [
    {
      "kind": "technical_term",
      "value": "欠驱动灵巧手",
      "start": 40,
      "end": 46
    },
    {
      "kind": "technical_term",
      "value": "抓取候选",
      "start": 7,
      "end": 11
    }
  ],
  "source_sentence_ids": [
    201,
    202
  ],
  "warnings": [
    "上述锚点是正则/词典提取候选，不是完整的事实语义表示。",
    "数字集合一致不代表数值与对象、单位、正负方向和比较关系保持一致。",
    "否定、条件、因果和限定词必须连同其作用对象一起核对。"
  ]
}
```

**范例库推荐策略（2—3条，按章节/语步过滤并做多样性重排）**
- **分类综述型 / RELATED_WORK_TAXONOMY**：按传感、算法、任务或评价维度组织综述
  - 论证路径：确定分类轴 → 给出类别 → 逐类说明代表性特征 → 总结类别间联系与差异
  - 节奏建议：分类句较短，类别说明句长短交替
  - 句法选择：分类维度前置；类别作主语；对照结构
  - 原创槽位模板：从【分类维度】看，相关方法可归纳为【类别A】、【类别B】和【类别C】。各类方法分别侧重【差异化目标】，其适用范围与数据要求也不相同。
  - 适用：综述章节；多种方法确实存在稳定分类依据
  - 避免：类别之间交叉严重；分类只是罗列名称
  - 事实约束：分类标准前后一致；不制造虚假的互斥关系
  - 来源标识：CJIG_2026_DEXTEROUS_HAND_SURVEY, MANCHESTER_PHRASEBANK（抽象策略，不是原文摘录）
- **比较综合型 / RELATED_WORK_METHOD_CONTRAST**：突出方法间输入、机制和能力差异
  - 论证路径：共同目标 → 方法A关键机制 → 方法B关键机制 → 对本文任务的差异意义
  - 节奏建议：并列但不机械对称，第二分句可改变主语或信息顺序
  - 句法选择：方法作主语；共同目标前置；差异维度作句尾焦点
  - 原创槽位模板：两类方法均面向【共同任务】，但处理路径不同：【方法A】利用【机制A】获得【结果A】；【方法B】则通过【机制B】处理【问题B】。这一差异主要体现在【输入/约束/评价维度】。
  - 适用：比较相近但不等价的方法
  - 避免：不同论文实验条件不可直接比较
  - 事实约束：不把文献原始指标混成同一排名；说明比较依据
  - 来源标识：CN_INFO_CONTROL_2024_SLIP, CN_ROBOT_2021_STABLE_GRASP（抽象策略，不是原文摘录）

**旧版局部句式构式参考（精选，不是自动替换）**
- 转折、对比与权衡：保义条件：保留对照对象、比较指标及结论方向；没有权衡事实时不补造。；衔接：与前文共用参照时直接承接；转折保留真正差异。
  - 让步：尽管【事实A】，【事实B】仍然成立。
  - 双指标权衡：【指标A】改善的同时，【指标B】呈现【变化】。
- 主位推进与跨句衔接：保义条件：只沿真实技术关系推进；不可仅靠实体共现推断关系，指代必须唯一。；衔接：核对旧信息与新信息，必要时恢复明确名称或保留主题恒定。
  - 恒定主位：【同一技术对象】的【新增属性】为【事实】。
  - 线性推进：【前句输出】经【已有处理】得到【后续对象】。

**来源说明**
- CJIG_2026_DEXTEROUS_HAND_SURVEY：机器人灵巧手：迈向通用操作的关键技术（中国图象图形学报，2026；abstract_and_issue_metadata_reviewed）https://cjig.cn/zh/issue/2026/6/
- CN_INFO_CONTROL_2024_SLIP：基于注意力机制和视触融合的机器人抓取滑动检测（信息与控制，2024；full_text_pdf_reviewed）https://xk.sia.cn/cn/article/pdf/preview/10.13976/j.cnki.xk.2023.2598.pdf
- CN_ROBOT_2021_STABLE_GRASP：基于视觉感知和触觉先验知识学习的机器人稳定抓取（机器人，2021；full_text_pdf_reviewed）https://robot.sia.cn/cn/article/pdf/preview/10.13973/j.cnki.robot.200040.pdf
- MANCHESTER_PHRASEBANK：Academic Phrasebank（University of Manchester resource，2023；public_resource_reviewed）https://www.phrasebank.manchester.ac.uk/

---

## 4. e7139b063ecc5478 · body/ch01_introduction.tex:88–88
章节：绪论 / 研究问题及关键技术难点（introduction）
段落功能候选：derive_gap_from_sensor_or_platform、state_objective_and_contribution
编辑目标：增加句法骨架和主语变化、改善长短句节奏

**前文语境**
- 小节开头或无可用前文

**待编辑完整段落（原始 TeX）**
机器人机构、驱动耦合与曲面阵列决定操作的执行方式和可用观测；抓取候选经过可达性筛选与物理执行后形成专家轨迹，轨迹中的状态、动作和传感器记录还需建立一致的时间及来源关系；真实与仿真触觉之间的差异进一步引出完整观测层面的跨域重建问题。
围绕上述关系，本文研究三个相互衔接的问题：

**后文语境**
- 如何在欠驱动灵巧手约束下构建可执行、可追溯的多模态示教数据？
- 该问题涵盖机器人与触觉模型、抓取候选生成、机械臂可达性筛选、任务轨迹执行，以及状态、动作和观测的时间关联与来源组织。

**节奏与结构画像**
{
  "sentence_count": 2,
  "lengths_han": [
    109,
    19
  ],
  "mean_han": 64,
  "sd_han": 45.0,
  "cv_han": 0.7031,
  "min_han": 19,
  "max_han": 109,
  "p25_han": 41.5,
  "median_han": 64.0,
  "p75_han": 86.5,
  "adjacent_length_delta_mean": 90,
  "short_sentence_count": 0,
  "long_sentence_count": 1,
  "short_run_count": 0,
  "clause_counts": [
    4,
    2
  ],
  "long_sentence_outliers": [
    {
      "sentence_id": 203,
      "han": 109,
      "clause_count": 4,
      "text": "机器人机构、驱动耦合与曲面阵列决定操作的执行方式和可用观测；抓取候选经过可达性筛选与物理执行后形成专家轨迹，轨迹中的状态、动作和传感器记录还需建立一致的时间及来源关系；真实与仿真触觉之间的差异进一步引出完整观测层面的跨域重建问题。"
    }
  ],
  "frame_coverage": 0.5,
  "frame_counts": {
    "过程关系": 1
  },
  "frame_top_share": 1.0,
  "frame_normalized_entropy": 0.0,
  "repeated_openings": {},
  "rhythm_signals": [],
  "rhythm_uniformity_candidate": false,
  "technical_parameter_or_list_paragraph": false,
  "interpretation": "节奏统计仅用于定位候选段落；CV、熵和句长均不存在适用于所有章节的理想值。"
}

**检测证据**
- #None [review] V81_LONG_SENTENCE_OUTLIER：109个汉字，4个标点分句，明显长于段内中位数；检查多层并列、嵌套条件和指代关系；可拆分为事实句与解释句，或将条件前置。若长句承载不可分割的定义/推导，可保留。

**事实保护锚点**
```json
{
  "numbers_with_units": [],
  "formulas": [],
  "citations": [],
  "references": [],
  "labels": [],
  "negative_or_exclusion_phrases": [],
  "scope_conditions": [],
  "causal_relations": [],
  "claim_qualifiers": [],
  "result_polarity_terms": [],
  "acronyms": [],
  "technical_terms": [
    {
      "kind": "technical_term",
      "value": "抓取候选",
      "start": 30,
      "end": 34
    },
    {
      "kind": "technical_term",
      "value": "仿真触觉",
      "start": 87,
      "end": 91
    }
  ],
  "source_sentence_ids": [
    203,
    204
  ],
  "warnings": [
    "上述锚点是正则/词典提取候选，不是完整的事实语义表示。",
    "数字集合一致不代表数值与对象、单位、正负方向和比较关系保持一致。",
    "否定、条件、因果和限定词必须连同其作用对象一起核对。"
  ]
}
```

**范例库推荐策略（2—3条，按章节/语步过滤并做多样性重排）**
- **约束驱动型 / INTRO_SENSOR_SPECIFIC_GAP**：把研究空白具体落在本文平台能力与任务需求的交界处
  - 论证路径：现有方法依赖的数据/能力 → 本文设备实际可提供的信息 → 二者不匹配之处 → 针对性设计必要性
  - 节奏建议：先陈述已有方法条件，再以转折突出本文平台差异
  - 句法选择：方法作主语；设备作话题；因果关系后置
  - 原创槽位模板：现有【评价/处理方法】通常需要【输入信息】。本文采用的【设备/数据】能够提供【实际可用信息】，但无法直接获得【缺失信息】，因此需要围绕【现有信号】重新设计【指标/处理流程】。
  - 适用：传感器通道、分辨率或采样频率不同；方法迁移受硬件约束
  - 避免：设备限制没有实测或规格依据
  - 事实约束：不将‘当前设备不支持’写成‘所有设备均无法’
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CN_INFO_CONTROL_2024_SLIP（抽象策略，不是原文摘录）
- **递进收束型 / INTRO_OBJECTIVE_AFTER_GAP**：在问题论证完成后自然提出本文工作
  - 论证路径：前述约束/缺口 → 本文研究目标 → 方法核心动作 → 预期验证对象
  - 节奏建议：两句即可完成目标与验证范围，不额外堆叠意义套话
  - 句法选择：本文作主语；目标前置；方法名后置
  - 原创槽位模板：针对上述【具体问题】，本文研究【目标】，并设计【方法/框架】以实现【可检验功能】。相关效果通过【实验对象/任务】进行评价。
  - 适用：引言结尾；章节研究目标说明
  - 避免：研究目标尚未由正文实验覆盖
  - 事实约束：不将计划工作写成已完成成果
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CN_INFO_CONTROL_2024_SLIP, CAS_THESIS_GUIDELINE（抽象策略，不是原文摘录）
- **比较综合型 / INTRO_PRIOR_WORK_BY_FUNCTION**：按研究问题或技术功能归纳文献，而非逐篇报菜名
  - 论证路径：先界定研究子问题 → 将已有工作按技术路线分组 → 比较各组解决的问题 → 引出仍未覆盖的条件
  - 节奏建议：总括句后接两句有差异的说明，避免连续‘某某提出’
  - 句法选择：方法路线作主语；功能对照句；研究对象前置
  - 原创槽位模板：围绕【子问题】，已有研究主要从【路线A】和【路线B】展开。前者侧重【功能/信息】，后者则利用【不同机制】处理【问题】；两类方法在【适用条件或输入要求】上有所区别。
  - 适用：相关工作较多且能合理分类；需要说明研究路线差异
  - 避免：文献不足以支持分类；只为追求句式变化而合并不同方法
  - 事实约束：每项归纳可追溯到引用文献；保留关键方法归属
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CN_INFO_CONTROL_2024_SLIP（抽象策略，不是原文摘录）

**旧版局部句式构式参考（精选，不是自动替换）**
- 递进、时间和顺序：保义条件：区分同时、先后、补充和范围扩展；不可制造步骤关系。；衔接：选择前句输出、主题或已知目标作为自然承接。
  - 时间衔接：【前置步骤】结束后，执行【下一步骤】。
  - 输出承接：【前步输出】用于【已有后续操作】。
- 主位推进与跨句衔接：保义条件：只沿真实技术关系推进；不可仅靠实体共现推断关系，指代必须唯一。；衔接：核对旧信息与新信息，必要时恢复明确名称或保留主题恒定。
  - 恒定主位：【同一技术对象】的【新增属性】为【事实】。
  - 线性推进：【前句输出】经【已有处理】得到【后续对象】。

**来源说明**
- CAS_THESIS_GUIDELINE：中国科学院大学研究生学位论文撰写规范指导意见（Institutional thesis guideline，2021；public_guideline_reviewed）https://www.las.cas.cn/yjsjy2021/pyyxw/xwglgd2021/202112/t20211229_6329144.html
- CN_INFO_CONTROL_2024_SLIP：基于注意力机制和视触融合的机器人抓取滑动检测（信息与控制，2024；full_text_pdf_reviewed）https://xk.sia.cn/cn/article/pdf/preview/10.13976/j.cnki.xk.2023.2598.pdf
- CN_ROBOT_2021_STABLE_GRASP：基于视觉感知和触觉先验知识学习的机器人稳定抓取（机器人，2021；full_text_pdf_reviewed）https://robot.sia.cn/cn/article/pdf/preview/10.13973/j.cnki.robot.200040.pdf

---

## 5. 619ea8c22acc405a · body/ch01_introduction.tex:101–101
章节：绪论 / 主要研究内容及技术路线（introduction）
段落功能候选：derive_gap_from_sensor_or_platform
编辑目标：增加句法骨架和主语变化、改善长短句节奏

**前文语境**
- 本文的研究围绕三个方面展开。

**待编辑完整段落（原始 TeX）**
在机器人仿真与曲面触觉建模方面，基于MuJoCo建立RM75B机械臂和六驱动欠驱动灵巧手的组合模型，设计适应指节、指尖和手掌不同曲面形态的分区域阵列生成方法，构建16个触觉Patch和712个采样单元，并形成统一的触觉读出与处理流程。
该工作将机构运动、局部接触和触觉观测连接到同一仿真平台，为多任务示教提供执行和感知基础。

**后文语境**
- 在可执行示教生成与数据组织方面，将GraspQP评价指标适配到六驱动手部代理，参考DexEvolve的物理反馈搜索思路，并通过腕姿格点扩展、逆运动学筛选和分阶段执行生成专家轨迹。
- 四种初始生成路线在15个固定物体上接入共享分级流程，分别覆盖15、13、10和10个对象，严格回放通过0、2、4和1个。

**节奏与结构画像**
{
  "sentence_count": 2,
  "lengths_han": [
    90,
    41
  ],
  "mean_han": 65.5,
  "sd_han": 24.5,
  "cv_han": 0.374,
  "min_han": 41,
  "max_han": 90,
  "p25_han": 53.25,
  "median_han": 65.5,
  "p75_han": 77.75,
  "adjacent_length_delta_mean": 49,
  "short_sentence_count": 0,
  "long_sentence_count": 1,
  "short_run_count": 0,
  "clause_counts": [
    5,
    2
  ],
  "long_sentence_outliers": [
    {
      "sentence_id": 212,
      "han": 90,
      "clause_count": 5,
      "text": "在机器人仿真与曲面触觉建模方面，基于MuJoCo建立RM75B机械臂和六驱动欠驱动灵巧手的组合模型，设计适应指节、指尖和手掌不同曲面形态的分区域阵列生成方法，构建16个触觉Patch和712个采样单元，并形成统一的触觉读出与处理流程。"
    }
  ],
  "frame_coverage": 0.5,
  "frame_counts": {
    "转换关系": 1
  },
  "frame_top_share": 1.0,
  "frame_normalized_entropy": 0.0,
  "repeated_openings": {},
  "rhythm_signals": [],
  "rhythm_uniformity_candidate": false,
  "technical_parameter_or_list_paragraph": false,
  "interpretation": "节奏统计仅用于定位候选段落；CV、熵和句长均不存在适用于所有章节的理想值。"
}

**检测证据**
- #None [review] V81_LONG_SENTENCE_OUTLIER：90个汉字，5个标点分句，明显长于段内中位数；检查多层并列、嵌套条件和指代关系；可拆分为事实句与解释句，或将条件前置。若长句承载不可分割的定义/推导，可保留。

**事实保护锚点**
```json
{
  "numbers_with_units": [
    {
      "kind": "number",
      "value": "16个",
      "start": 81,
      "end": 84
    },
    {
      "kind": "number",
      "value": "712个",
      "start": 92,
      "end": 96
    }
  ],
  "formulas": [],
  "citations": [],
  "references": [],
  "labels": [],
  "negative_or_exclusion_phrases": [],
  "scope_conditions": [],
  "causal_relations": [],
  "claim_qualifiers": [],
  "result_polarity_terms": [],
  "acronyms": [],
  "technical_terms": [
    {
      "kind": "technical_term",
      "value": "欠驱动灵巧手",
      "start": 38,
      "end": 44
    },
    {
      "kind": "technical_term",
      "value": "机器人仿真",
      "start": 1,
      "end": 6
    },
    {
      "kind": "technical_term",
      "value": "机械臂",
      "start": 31,
      "end": 34
    }
  ],
  "source_sentence_ids": [
    212,
    213
  ],
  "warnings": [
    "上述锚点是正则/词典提取候选，不是完整的事实语义表示。",
    "数字集合一致不代表数值与对象、单位、正负方向和比较关系保持一致。",
    "否定、条件、因果和限定词必须连同其作用对象一起核对。"
  ]
}
```

**范例库推荐策略（2—3条，按章节/语步过滤并做多样性重排）**
- **约束驱动型 / INTRO_SENSOR_SPECIFIC_GAP**：把研究空白具体落在本文平台能力与任务需求的交界处
  - 论证路径：现有方法依赖的数据/能力 → 本文设备实际可提供的信息 → 二者不匹配之处 → 针对性设计必要性
  - 节奏建议：先陈述已有方法条件，再以转折突出本文平台差异
  - 句法选择：方法作主语；设备作话题；因果关系后置
  - 原创槽位模板：现有【评价/处理方法】通常需要【输入信息】。本文采用的【设备/数据】能够提供【实际可用信息】，但无法直接获得【缺失信息】，因此需要围绕【现有信号】重新设计【指标/处理流程】。
  - 适用：传感器通道、分辨率或采样频率不同；方法迁移受硬件约束
  - 避免：设备限制没有实测或规格依据
  - 事实约束：不将‘当前设备不支持’写成‘所有设备均无法’
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CN_INFO_CONTROL_2024_SLIP（抽象策略，不是原文摘录）
- **递进收束型 / INTRO_CONTEXT_NARROWING**：从领域发展过渡到本文具体任务
  - 论证路径：领域变化或应用需求 → 当前系统能力/任务要求 → 聚焦到本文研究对象
  - 节奏建议：先用较完整的背景句建立范围，再以较短句落到具体任务
  - 句法选择：时间/条件状语前置；领域对象作主语；第二句以具体任务作话题
  - 原创槽位模板：随着【相关技术或应用条件】的发展，【领域能力/任务形态】发生了【有依据的变化】。在【具体任务】中，仍需解决【直接相关的问题】。
  - 适用：绪论开头；研究背景从宏观转向具体任务
  - 避免：背景已在上一段交代；缺少领域发展证据
  - 事实约束：不添加未经证实的趋势判断；避免空泛的‘随着快速发展’开头连续出现
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CAS_THESIS_GUIDELINE（抽象策略，不是原文摘录）
- **比较综合型 / INTRO_PRIOR_WORK_BY_FUNCTION**：按研究问题或技术功能归纳文献，而非逐篇报菜名
  - 论证路径：先界定研究子问题 → 将已有工作按技术路线分组 → 比较各组解决的问题 → 引出仍未覆盖的条件
  - 节奏建议：总括句后接两句有差异的说明，避免连续‘某某提出’
  - 句法选择：方法路线作主语；功能对照句；研究对象前置
  - 原创槽位模板：围绕【子问题】，已有研究主要从【路线A】和【路线B】展开。前者侧重【功能/信息】，后者则利用【不同机制】处理【问题】；两类方法在【适用条件或输入要求】上有所区别。
  - 适用：相关工作较多且能合理分类；需要说明研究路线差异
  - 避免：文献不足以支持分类；只为追求句式变化而合并不同方法
  - 事实约束：每项归纳可追溯到引用文献；保留关键方法归属
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CN_INFO_CONTROL_2024_SLIP（抽象策略，不是原文摘录）

**旧版局部句式构式参考（精选，不是自动替换）**
- 主位推进与跨句衔接：保义条件：只沿真实技术关系推进；不可仅靠实体共现推断关系，指代必须唯一。；衔接：核对旧信息与新信息，必要时恢复明确名称或保留主题恒定。
  - 恒定主位：【同一技术对象】的【新增属性】为【事实】。
  - 线性推进：【前句输出】经【已有处理】得到【后续对象】。
- 方法句主语与语序变化：保义条件：区分设计目标与实际结果；保持方法归属、主动被动施事、输入输出、处理顺序。；衔接：前句已交代方法时可承接对象；避免连续使用“本文”或“通过”；必要时补回明确主语。
  - 技术对象为主语：【方法】对【输入】执行【操作】，得到【输出】。
  - 研究对象为主语：【研究对象】经【方法】处理后形成【输出】。

**来源说明**
- CAS_THESIS_GUIDELINE：中国科学院大学研究生学位论文撰写规范指导意见（Institutional thesis guideline，2021；public_guideline_reviewed）https://www.las.cas.cn/yjsjy2021/pyyxw/xwglgd2021/202112/t20211229_6329144.html
- CN_INFO_CONTROL_2024_SLIP：基于注意力机制和视触融合的机器人抓取滑动检测（信息与控制，2024；full_text_pdf_reviewed）https://xk.sia.cn/cn/article/pdf/preview/10.13976/j.cnki.xk.2023.2598.pdf
- CN_ROBOT_2021_STABLE_GRASP：基于视觉感知和触觉先验知识学习的机器人稳定抓取（机器人，2021；full_text_pdf_reviewed）https://robot.sia.cn/cn/article/pdf/preview/10.13973/j.cnki.robot.200040.pdf

---

## 6. d518c21175a6ccb6 · body/ch01_introduction.tex:105–105
章节：绪论 / 主要研究内容及技术路线（introduction）
段落功能候选：derive_gap_from_sensor_or_platform
编辑目标：增加句法骨架和主语变化、改善长短句节奏、明确方法动机、输入输出和变量含义

**前文语境**
- 进一步统一状态、动作、视觉和触觉字段，建立执行前观测、控制命令与执行后状态的时间关联，采用来源清单和质量检查组织示教数据。
- Sugar Box指定源抓取附近的10条局部初态扰动记录均满足严格回放要求，程序化装配记录则用于分析运输阶段的抓持保持。

**待编辑完整段落（原始 TeX）**
在触觉跨域重建方面，利用真实触觉统计先验构造仿真探针伪配对，分别训练双域变分自编码器，并以GRU建立潜变量映射；进一步引入共享参数向量场，将直接映射扩展为逐步积分更新，并结合对抗优化、多视角判别和残差修正。
在指定SWD评价下，共享向量场单步输出相对未转换仿真输入下降约50\%。
七方法对照中，改进潜变量映射的SWD约为0.20、MMD约为0.33，均为本组最低。
局部邻域覆盖、输入依赖和幅值稳定性呈现不同变化，说明触觉跨域重建需要结合多维指标评价。

**后文语境**
- 小节结尾或无可用后文

**节奏与结构画像**
{
  "sentence_count": 4,
  "lengths_han": [
    92,
    27,
    24,
    40
  ],
  "mean_han": 45.75,
  "sd_han": 27.37,
  "cv_han": 0.5983,
  "min_han": 24,
  "max_han": 92,
  "p25_han": 26.25,
  "median_han": 33.5,
  "p75_han": 53.0,
  "adjacent_length_delta_mean": 28,
  "short_sentence_count": 0,
  "long_sentence_count": 1,
  "short_run_count": 0,
  "clause_counts": [
    7,
    2,
    3,
    2
  ],
  "long_sentence_outliers": [
    {
      "sentence_id": 218,
      "han": 92,
      "clause_count": 7,
      "text": "在触觉跨域重建方面，利用真实触觉统计先验构造仿真探针伪配对，分别训练双域变分自编码器，并以GRU建立潜变量映射；进一步引入共享参数向量场，将直接映射扩展为逐步积分更新，并结合对抗优化、多视角判别和残差修正。"
    }
  ],
  "frame_coverage": 0.5,
  "frame_counts": {
    "条件推论": 1,
    "主体执行动作": 1
  },
  "frame_top_share": 0.5,
  "frame_normalized_entropy": 1.0,
  "repeated_openings": {},
  "rhythm_signals": [],
  "rhythm_uniformity_candidate": false,
  "technical_parameter_or_list_paragraph": false,
  "interpretation": "节奏统计仅用于定位候选段落；CV、熵和句长均不存在适用于所有章节的理想值。"
}

**检测证据**
- #None [review] V81_LONG_SENTENCE_OUTLIER：92个汉字，7个标点分句，明显长于段内中位数；检查多层并列、嵌套条件和指代关系；可拆分为事实句与解释句，或将条件前置。若长句承载不可分割的定义/推导，可保留。

**事实保护锚点**
```json
{
  "numbers_with_units": [
    {
      "kind": "number",
      "value": "50",
      "start": 135,
      "end": 137
    },
    {
      "kind": "number",
      "value": "0.20",
      "start": 161,
      "end": 165
    },
    {
      "kind": "number",
      "value": "0.33",
      "start": 171,
      "end": 175
    }
  ],
  "formulas": [],
  "citations": [],
  "references": [],
  "labels": [],
  "negative_or_exclusion_phrases": [],
  "scope_conditions": [],
  "causal_relations": [],
  "claim_qualifiers": [
    {
      "kind": "qualifier",
      "value": "约",
      "start": 134,
      "end": 135
    },
    {
      "kind": "qualifier",
      "value": "约",
      "start": 157,
      "end": 158
    },
    {
      "kind": "qualifier",
      "value": "约",
      "start": 167,
      "end": 168
    }
  ],
  "result_polarity_terms": [
    {
      "kind": "result_polarity",
      "value": "共享向量场单步输出相对未转换仿真输入下降约50",
      "trigger": "下降",
      "start": 114,
      "end": 137
    },
    {
      "kind": "result_polarity",
      "value": "局部邻域覆盖、输入依赖和幅值稳定性呈现不同变化",
      "trigger": "变化",
      "start": 181,
      "end": 205
    }
  ],
  "acronyms": [],
  "technical_terms": [
    {
      "kind": "technical_term",
      "value": "共享参数向量场",
      "start": 61,
      "end": 68
    },
    {
      "kind": "technical_term",
      "value": "触觉跨域重建",
      "start": 1,
      "end": 7
    },
    {
      "kind": "technical_term",
      "value": "触觉跨域重建",
      "start": 208,
      "end": 214
    },
    {
      "kind": "technical_term",
      "value": "潜变量映射",
      "start": 50,
      "end": 55
    },
    {
      "kind": "technical_term",
      "value": "潜变量映射",
      "start": 148,
      "end": 153
    },
    {
      "kind": "technical_term",
      "value": "对抗优化",
      "start": 87,
      "end": 91
    },
    {
      "kind": "technical_term",
      "value": "真实触觉",
      "start": 12,
      "end": 16
    },
    {
      "kind": "technical_term",
      "value": "伪配对",
      "start": 26,
      "end": 29
    }
  ],
  "source_sentence_ids": [
    218,
    219,
    220,
    221
  ],
  "warnings": [
    "上述锚点是正则/词典提取候选，不是完整的事实语义表示。",
    "数字集合一致不代表数值与对象、单位、正负方向和比较关系保持一致。",
    "否定、条件、因果和限定词必须连同其作用对象一起核对。"
  ]
}
```

**范例库推荐策略（2—3条，按章节/语步过滤并做多样性重排）**
- **比较综合型 / INTRO_PRIOR_WORK_BY_FUNCTION**：按研究问题或技术功能归纳文献，而非逐篇报菜名
  - 论证路径：先界定研究子问题 → 将已有工作按技术路线分组 → 比较各组解决的问题 → 引出仍未覆盖的条件
  - 节奏建议：总括句后接两句有差异的说明，避免连续‘某某提出’
  - 句法选择：方法路线作主语；功能对照句；研究对象前置
  - 原创槽位模板：围绕【子问题】，已有研究主要从【路线A】和【路线B】展开。前者侧重【功能/信息】，后者则利用【不同机制】处理【问题】；两类方法在【适用条件或输入要求】上有所区别。
  - 适用：相关工作较多且能合理分类；需要说明研究路线差异
  - 避免：文献不足以支持分类；只为追求句式变化而合并不同方法
  - 事实约束：每项归纳可追溯到引用文献；保留关键方法归属
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CN_INFO_CONTROL_2024_SLIP（抽象策略，不是原文摘录）
- **递进收束型 / INTRO_OBJECTIVE_AFTER_GAP**：在问题论证完成后自然提出本文工作
  - 论证路径：前述约束/缺口 → 本文研究目标 → 方法核心动作 → 预期验证对象
  - 节奏建议：两句即可完成目标与验证范围，不额外堆叠意义套话
  - 句法选择：本文作主语；目标前置；方法名后置
  - 原创槽位模板：针对上述【具体问题】，本文研究【目标】，并设计【方法/框架】以实现【可检验功能】。相关效果通过【实验对象/任务】进行评价。
  - 适用：引言结尾；章节研究目标说明
  - 避免：研究目标尚未由正文实验覆盖
  - 事实约束：不将计划工作写成已完成成果
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CN_INFO_CONTROL_2024_SLIP, CAS_THESIS_GUIDELINE（抽象策略，不是原文摘录）
- **约束驱动型 / INTRO_SENSOR_SPECIFIC_GAP**：把研究空白具体落在本文平台能力与任务需求的交界处
  - 论证路径：现有方法依赖的数据/能力 → 本文设备实际可提供的信息 → 二者不匹配之处 → 针对性设计必要性
  - 节奏建议：先陈述已有方法条件，再以转折突出本文平台差异
  - 句法选择：方法作主语；设备作话题；因果关系后置
  - 原创槽位模板：现有【评价/处理方法】通常需要【输入信息】。本文采用的【设备/数据】能够提供【实际可用信息】，但无法直接获得【缺失信息】，因此需要围绕【现有信号】重新设计【指标/处理流程】。
  - 适用：传感器通道、分辨率或采样频率不同；方法迁移受硬件约束
  - 避免：设备限制没有实测或规格依据
  - 事实约束：不将‘当前设备不支持’写成‘所有设备均无法’
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CN_INFO_CONTROL_2024_SLIP（抽象策略，不是原文摘录）

**旧版局部句式构式参考（精选，不是自动替换）**
- 递进、时间和顺序：保义条件：区分同时、先后、补充和范围扩展；不可制造步骤关系。；衔接：选择前句输出、主题或已知目标作为自然承接。
  - 时间衔接：【前置步骤】结束后，执行【下一步骤】。
  - 输出承接：【前步输出】用于【已有后续操作】。
- 平行分句的关系化组织：保义条件：并列不是错误；保持每项对应关系、并行/顺序和共同条件，不得擅自连接成流水线。；衔接：仅当原文存在依赖时采用输入输出链；否则按对象归类或保留平行。
  - 模块分工：【模块A】处理【对象A】；【模块B】承担【任务B】。
  - 共同功能：【对象集合】共同承担【已知功能】，各自处理【逐项对象】。

**来源说明**
- CAS_THESIS_GUIDELINE：中国科学院大学研究生学位论文撰写规范指导意见（Institutional thesis guideline，2021；public_guideline_reviewed）https://www.las.cas.cn/yjsjy2021/pyyxw/xwglgd2021/202112/t20211229_6329144.html
- CN_INFO_CONTROL_2024_SLIP：基于注意力机制和视触融合的机器人抓取滑动检测（信息与控制，2024；full_text_pdf_reviewed）https://xk.sia.cn/cn/article/pdf/preview/10.13976/j.cnki.xk.2023.2598.pdf
- CN_ROBOT_2021_STABLE_GRASP：基于视觉感知和触觉先验知识学习的机器人稳定抓取（机器人，2021；full_text_pdf_reviewed）https://robot.sia.cn/cn/article/pdf/preview/10.13973/j.cnki.robot.200040.pdf

---

## 7. 2c12bfe2f2b7a92d · body/ch01_introduction.tex:110–110
章节：绪论 / 论文组织结构（introduction）
段落功能候选：establish_field_and_narrow_scope
编辑目标：增加句法骨架和主语变化、改善长短句节奏、明确方法动机、输入输出和变量含义

**前文语境**
- 小节开头或无可用前文

**待编辑完整段落（原始 TeX）**
全文由四章主体和结论组成。
第一章说明研究背景、相关工作与研究问题；第二章介绍机器人模型、控制及触觉观测的仿真基础；第三章贯通抓取候选筛选、专家示教生成和数据质量控制，说明任务轨迹如何转化为可使用的多模态示教；第四章从真实与仿真触觉差异出发，研究统计伪配对、双域表示及潜变量映射，并进一步讨论共享向量场、对抗优化和多维评价。
结论部分归纳研究成果与未来工作。

**后文语境**
- 第二、三章围绕机器人执行记录组织多模态数组与来源清单，以NumPy压缩数组文件（NPZ）和Manifest清单关联原始轨迹及派生数据，并按需要转换为LeRobot格式。
- 第四章以独立组织的真实、自然任务仿真和统计伪配对触觉窗口为对象，研究跨域重建。

**节奏与结构画像**
{
  "sentence_count": 3,
  "lengths_han": [
    12,
    136,
    15
  ],
  "mean_han": 54.33,
  "sd_han": 57.76,
  "cv_han": 1.0631,
  "min_han": 12,
  "max_han": 136,
  "p25_han": 13.5,
  "median_han": 15,
  "p75_han": 75.5,
  "adjacent_length_delta_mean": 122.5,
  "short_sentence_count": 2,
  "long_sentence_count": 1,
  "short_run_count": 0,
  "clause_counts": [
    1,
    7,
    1
  ],
  "long_sentence_outliers": [
    {
      "sentence_id": 223,
      "han": 136,
      "clause_count": 7,
      "text": "第一章说明研究背景、相关工作与研究问题；第二章介绍机器人模型、控制及触觉观测的仿真基础；第三章贯通抓取候选筛选、专家示教生成和数据质量控制，说明任务轨迹如何转化为可使用的多模态示教；第四章从真实与仿真触觉差异出发，研究统计伪配对、双域表示及潜变量映射，并进一步讨论共享向量场、对抗优化和多维评价。"
    }
  ],
  "frame_coverage": 0.6667,
  "frame_counts": {
    "组成": 1,
    "结果推论": 1
  },
  "frame_top_share": 0.5,
  "frame_normalized_entropy": 1.0,
  "repeated_openings": {},
  "rhythm_signals": [],
  "rhythm_uniformity_candidate": false,
  "technical_parameter_or_list_paragraph": false,
  "interpretation": "节奏统计仅用于定位候选段落；CV、熵和句长均不存在适用于所有章节的理想值。"
}

**检测证据**
- #None [review] V81_LONG_SENTENCE_OUTLIER：136个汉字，7个标点分句，明显长于段内中位数；检查多层并列、嵌套条件和指代关系；可拆分为事实句与解释句，或将条件前置。若长句承载不可分割的定义/推导，可保留。

**事实保护锚点**
```json
{
  "numbers_with_units": [],
  "formulas": [],
  "citations": [],
  "references": [],
  "labels": [],
  "negative_or_exclusion_phrases": [],
  "scope_conditions": [],
  "causal_relations": [],
  "claim_qualifiers": [],
  "result_polarity_terms": [],
  "acronyms": [],
  "technical_terms": [
    {
      "kind": "technical_term",
      "value": "潜变量映射",
      "start": 134,
      "end": 139
    },
    {
      "kind": "technical_term",
      "value": "抓取候选",
      "start": 63,
      "end": 67
    },
    {
      "kind": "technical_term",
      "value": "对抗优化",
      "start": 152,
      "end": 156
    },
    {
      "kind": "technical_term",
      "value": "仿真触觉",
      "start": 112,
      "end": 116
    },
    {
      "kind": "technical_term",
      "value": "伪配对",
      "start": 125,
      "end": 128
    }
  ],
  "source_sentence_ids": [
    222,
    223,
    224
  ],
  "warnings": [
    "上述锚点是正则/词典提取候选，不是完整的事实语义表示。",
    "数字集合一致不代表数值与对象、单位、正负方向和比较关系保持一致。",
    "否定、条件、因果和限定词必须连同其作用对象一起核对。"
  ]
}
```

**范例库推荐策略（2—3条，按章节/语步过滤并做多样性重排）**
- **递进收束型 / INTRO_CONTEXT_NARROWING**：从领域发展过渡到本文具体任务
  - 论证路径：领域变化或应用需求 → 当前系统能力/任务要求 → 聚焦到本文研究对象
  - 节奏建议：先用较完整的背景句建立范围，再以较短句落到具体任务
  - 句法选择：时间/条件状语前置；领域对象作主语；第二句以具体任务作话题
  - 原创槽位模板：随着【相关技术或应用条件】的发展，【领域能力/任务形态】发生了【有依据的变化】。在【具体任务】中，仍需解决【直接相关的问题】。
  - 适用：绪论开头；研究背景从宏观转向具体任务
  - 避免：背景已在上一段交代；缺少领域发展证据
  - 事实约束：不添加未经证实的趋势判断；避免空泛的‘随着快速发展’开头连续出现
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CAS_THESIS_GUIDELINE（抽象策略，不是原文摘录）
- **约束驱动型 / INTRO_TASK_CONSTRAINT_GAP**：从实际任务约束推导研究问题
  - 论证路径：任务目标 → 现有信息/硬件/计算条件 → 约束造成的具体困难 → 研究问题
  - 节奏建议：中长句说明任务与约束，短句明确研究问题
  - 句法选择：任务作主语；条件前置；以约束为主语解释影响
  - 原创槽位模板：【任务】要求系统同时获得【信息/能力A】与【信息/能力B】。但在【具体条件】下，【现有方案】受到【可核实约束】影响，难以直接完成【目标】。
  - 适用：传感器能力有限；模型输入不完整；仿真/实机条件存在差异
  - 避免：约束只是猜测；将局部困难扩大成整个领域空白
  - 事实约束：明确约束来源；不夸大现有方法不足
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CN_INFO_CONTROL_2024_SLIP（抽象策略，不是原文摘录）
- **比较综合型 / INTRO_PRIOR_WORK_BY_FUNCTION**：按研究问题或技术功能归纳文献，而非逐篇报菜名
  - 论证路径：先界定研究子问题 → 将已有工作按技术路线分组 → 比较各组解决的问题 → 引出仍未覆盖的条件
  - 节奏建议：总括句后接两句有差异的说明，避免连续‘某某提出’
  - 句法选择：方法路线作主语；功能对照句；研究对象前置
  - 原创槽位模板：围绕【子问题】，已有研究主要从【路线A】和【路线B】展开。前者侧重【功能/信息】，后者则利用【不同机制】处理【问题】；两类方法在【适用条件或输入要求】上有所区别。
  - 适用：相关工作较多且能合理分类；需要说明研究路线差异
  - 避免：文献不足以支持分类；只为追求句式变化而合并不同方法
  - 事实约束：每项归纳可追溯到引用文献；保留关键方法归属
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CN_INFO_CONTROL_2024_SLIP（抽象策略，不是原文摘录）

**旧版局部句式构式参考（精选，不是自动替换）**
- 递进、时间和顺序：保义条件：区分同时、先后、补充和范围扩展；不可制造步骤关系。；衔接：选择前句输出、主题或已知目标作为自然承接。
  - 时间衔接：【前置步骤】结束后，执行【下一步骤】。
  - 输出承接：【前步输出】用于【已有后续操作】。
- 枚举与段落结构：保义条件：算法步骤、贡献列表和明确分类可保留枚举；不得删除项目或改变顺序。；衔接：以真实的分类依据或前后依赖取代机械序号；无依赖时保留并列。
  - 流程推进：【阶段A】完成后，【阶段B】继续处理【对象】。
  - 功能分类：按【分类依据】，将【对象】划分为【类别】。

**来源说明**
- CAS_THESIS_GUIDELINE：中国科学院大学研究生学位论文撰写规范指导意见（Institutional thesis guideline，2021；public_guideline_reviewed）https://www.las.cas.cn/yjsjy2021/pyyxw/xwglgd2021/202112/t20211229_6329144.html
- CN_INFO_CONTROL_2024_SLIP：基于注意力机制和视触融合的机器人抓取滑动检测（信息与控制，2024；full_text_pdf_reviewed）https://xk.sia.cn/cn/article/pdf/preview/10.13976/j.cnki.xk.2023.2598.pdf
- CN_ROBOT_2021_STABLE_GRASP：基于视觉感知和触觉先验知识学习的机器人稳定抓取（机器人，2021；full_text_pdf_reviewed）https://robot.sia.cn/cn/article/pdf/preview/10.13973/j.cnki.robot.200040.pdf

---

## 8. 127dbf9c2985a6ef · body/ch02_sections/section_surface_array_comparison.tex:10–10
章节：欠驱动灵巧手仿真环境构建及曲面触觉阵列建模 / 对照实验目的及参数设置（results）
段落功能候选：interpret_parameter_trend
编辑目标：增加句法骨架和主语变化、改善长短句节奏、明确方法动机、输入输出和变量含义

**前文语境**
- 整只手共设置16个感知区域，包括10个4×8指节阵列、5个7×8指尖阵列和1个7×16手掌阵列，总计712个触觉单元。
- 各区域按照真实阵列的行列规格及编号顺序组织，生成结果用于后续仿真模型中的触觉传感器布置。

**待编辑完整段落（原始 TeX）**
前节给出的分区域策略覆盖指节、指尖和手掌三类几何结构：指节采用基于PCA轴向和截面外壳的分段曲面参数化方法；指尖依据外表面轮廓组织采样位置，以适应末端逐渐收拢的几何形态；手掌采用网格参数域映射，通过二维投影和三角形重心插值恢复三维采样位置。

**后文语境**
- 外部几何对照选取三种通用曲面参数化方法：最小二乘保角映射（Least Squares Conformal Maps，LSCM）\cite{levy2002lscm}、尽可能刚性参数化（As-Rigid-As-Possible，ARAP）\cite{liu2008arap}和离散面积型参数化（Discrete Authalic）\cite{desbrun2002intrinsic}。
- 三种方法共用相应皮肤STL、候选外侧面及投影边界。

**节奏与结构画像**
{
  "sentence_count": 1,
  "lengths_han": [
    110
  ],
  "mean_han": 110,
  "sd_han": 0.0,
  "cv_han": 0.0,
  "min_han": 110,
  "max_han": 110,
  "p25_han": 110.0,
  "median_han": 110,
  "p75_han": 110.0,
  "adjacent_length_delta_mean": null,
  "short_sentence_count": 0,
  "long_sentence_count": 1,
  "short_run_count": 0,
  "clause_counts": [
    5
  ],
  "long_sentence_outliers": [
    {
      "sentence_id": 409,
      "han": 110,
      "clause_count": 5,
      "text": "前节给出的分区域策略覆盖指节、指尖和手掌三类几何结构：指节采用基于PCA轴向和截面外壳的分段曲面参数化方法；指尖依据外表面轮廓组织采样位置，以适应末端逐渐收拢的几何形态；手掌采用网格参数域映射，通过二维投影和三角形重心插值恢复三维采样位置。"
    }
  ],
  "frame_coverage": 1.0,
  "frame_counts": {
    "依据手段": 1
  },
  "frame_top_share": 1.0,
  "frame_normalized_entropy": 0.0,
  "repeated_openings": {},
  "rhythm_signals": [
    "已识别句式骨架集中"
  ],
  "rhythm_uniformity_candidate": false,
  "technical_parameter_or_list_paragraph": false,
  "interpretation": "节奏统计仅用于定位候选段落；CV、熵和句长均不存在适用于所有章节的理想值。"
}

**检测证据**
- #None [review] V81_LONG_SENTENCE_OUTLIER：110个汉字，5个标点分句，明显长于段内中位数；检查多层并列、嵌套条件和指代关系；可拆分为事实句与解释句，或将条件前置。若长句承载不可分割的定义/推导，可保留。

**事实保护锚点**
```json
{
  "numbers_with_units": [],
  "formulas": [],
  "citations": [],
  "references": [],
  "labels": [],
  "negative_or_exclusion_phrases": [],
  "scope_conditions": [],
  "causal_relations": [],
  "claim_qualifiers": [],
  "result_polarity_terms": [],
  "acronyms": [],
  "technical_terms": [],
  "source_sentence_ids": [
    409
  ],
  "warnings": [
    "上述锚点是正则/词典提取候选，不是完整的事实语义表示。",
    "数字集合一致不代表数值与对象、单位、正负方向和比较关系保持一致。",
    "否定、条件、因果和限定词必须连同其作用对象一起核对。"
  ]
}
```

**范例库推荐策略（2—3条，按章节/语步过滤并做多样性重排）**
- **机制解释型 / RESULT_TREND_AND_SELECTION**：解释趋势并说明最终配置选择依据
  - 论证路径：实验变量变化 → 指标趋势 → 关键拐点/饱和/退化 → 选择当前配置的理由
  - 节奏建议：趋势描述用长句，配置决策用短句收束
  - 句法选择：变量作主语；趋势作话题；条件从句后置
  - 原创槽位模板：随着【变量】增大，【指标】整体呈现【趋势】，但在【区间/条件】后变化趋缓（或出现反向变化）。综合【性能指标】与【资源/稳定性约束】，后续实验采用【配置】。
  - 适用：超参数分析；分辨率/序列长度/步数选择
  - 避免：只有单点数据却声称趋势；缺少选择依据
  - 事实约束：不从有限采样点外推连续规律
  - 来源标识：CN_INFO_CONTROL_2024_SLIP（抽象策略，不是原文摘录）
- **证据先行型 / RESULT_METRIC_COMPARISON**：报告定量变化并明确比较对象
  - 论证路径：对照方法/条件 → 指标变化 → 变化方向与幅度 → 对应实验含义
  - 节奏建议：数据句承载主要信息，后接较短解释句
  - 句法选择：对照条件前置；指标作主语；数值变化前置
  - 原创槽位模板：与【对照条件】相比，【当前方法/设置】的【指标】由【数值A】变化至【数值B】。这一差异反映了【指标所代表的具体性质】在当前条件下的变化。
  - 适用：基线比较；消融结果；跨条件评价
  - 避免：对照设置不公平或指标不可比
  - 事实约束：数值、单位、统计口径和方向不变
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CN_INFO_CONTROL_2024_SLIP, AAS_2026_ADAPTIVE_FORCE_GRASP（抽象策略，不是原文摘录）
- **权衡分析型 / RESULT_NEGATIVE_OR_MIXED**：如实呈现改善与退化并存的结果
  - 论证路径：指标A改善 → 指标B未改善/退化 → 两个指标分别对应的性质 → 对方法适用范围的解释
  - 节奏建议：转折对照句后补充解释，避免用连续免责句收尾
  - 句法选择：指标作主语；对照关系显化；解释句以性质作主语
  - 原创槽位模板：【设置】使【指标A】得到改善，但【指标B】同时出现【变化】。两项结果分别反映【性质A】和【性质B】，说明当前调整主要改变了【有证据支持的方面】。
  - 适用：负结果；多指标权衡；消融出现相反趋势
  - 避免：指标B并未真实退化；把随机波动写成确定机制
  - 事实约束：完整保留负结果和统计不确定性
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CN_INFO_CONTROL_2024_SLIP（抽象策略，不是原文摘录）

**旧版局部句式构式参考（精选，不是自动替换）**
- 平行分句的关系化组织：保义条件：并列不是错误；保持每项对应关系、并行/顺序和共同条件，不得擅自连接成流水线。；衔接：仅当原文存在依赖时采用输入输出链；否则按对象归类或保留平行。
  - 模块分工：【模块A】处理【对象A】；【模块B】承担【任务B】。
  - 共同功能：【对象集合】共同承担【已知功能】，各自处理【逐项对象】。
- 方法句主语与语序变化：保义条件：区分设计目标与实际结果；保持方法归属、主动被动施事、输入输出、处理顺序。；衔接：前句已交代方法时可承接对象；避免连续使用“本文”或“通过”；必要时补回明确主语。
  - 技术对象为主语：【方法】对【输入】执行【操作】，得到【输出】。
  - 研究对象为主语：【研究对象】经【方法】处理后形成【输出】。

**来源说明**
- AAS_2026_ADAPTIVE_FORCE_GRASP：基于“形态—感知—动作”仿生机理的机器人自适应力控抓取方法（自动化学报，2026；abstract_and_issue_metadata_reviewed）https://www.aas.net.cn/article/2026/5
- CN_INFO_CONTROL_2024_SLIP：基于注意力机制和视触融合的机器人抓取滑动检测（信息与控制，2024；full_text_pdf_reviewed）https://xk.sia.cn/cn/article/pdf/preview/10.13976/j.cnki.xk.2023.2598.pdf
- CN_ROBOT_2021_STABLE_GRASP：基于视觉感知和触觉先验知识学习的机器人稳定抓取（机器人，2021；full_text_pdf_reviewed）https://robot.sia.cn/cn/article/pdf/preview/10.13973/j.cnki.robot.200040.pdf

---

## 9. 34d85b51920fab88 · body/ch02_sections/section_surface_array_comparison.tex:181–181
章节：欠驱动灵巧手仿真环境构建及曲面触觉阵列建模 / 曲面阵列生成效果及触觉响应模式分析（discussion）
段落功能候选：interpret_mechanism
编辑目标：增加句法骨架和主语变化、改善长短句节奏、明确方法动机、输入输出和变量含义

**前文语境**
- 综合三类代表曲面的实验结果，本文采用的分区域建模方法能够适应RM75B机械臂与六驱动欠驱动灵巧手不同部位的几何结构，并完整生成与真实电子皮肤阵列规格对应的712个触觉单元。

**待编辑完整段落（原始 TeX）**
不同方法在各类曲面上的表现存在差异。
对于指节，基于PCA轴向和截面外壳的Segment方法能够保持较稳定的行列间距；对于指尖，指尖外壳拟合策略能够处理末端逐渐收拢的曲面结构，避免通用参数化方法在部分采样位置出现逆映射缺失；对于手掌，网格参数域映射能够利用不规则网格的投影关系生成规则阵列，获得与通用参数化方法接近的空间分布结果。

**后文语境**
- 三种通用参数化方法在成功生成的采样点上具有较小的曲面贴合误差，但在本实验的指尖边界条件下均出现了单元缺失。
- 相比之下，本文方法通过针对不同Patch建立相应的几何模型，完成了全部区域的阵列生成。

**节奏与结构画像**
{
  "sentence_count": 2,
  "lengths_han": [
    17,
    128
  ],
  "mean_han": 72.5,
  "sd_han": 55.5,
  "cv_han": 0.7655,
  "min_han": 17,
  "max_han": 128,
  "p25_han": 44.75,
  "median_han": 72.5,
  "p75_han": 100.25,
  "adjacent_length_delta_mean": 111,
  "short_sentence_count": 1,
  "long_sentence_count": 1,
  "short_run_count": 0,
  "clause_counts": [
    1,
    8
  ],
  "long_sentence_outliers": [
    {
      "sentence_id": 487,
      "han": 128,
      "clause_count": 8,
      "text": "对于指节，基于PCA轴向和截面外壳的Segment方法能够保持较稳定的行列间距；对于指尖，指尖外壳拟合策略能够处理末端逐渐收拢的曲面结构，避免通用参数化方法在部分采样位置出现逆映射缺失；对于手掌，网格参数域映射能够利用不规则网格的投影关系生成规则阵列，获得与通用参数化方法接近的空间分布结果。"
    }
  ],
  "frame_coverage": 0.5,
  "frame_counts": {
    "手段目的": 1
  },
  "frame_top_share": 1.0,
  "frame_normalized_entropy": 0.0,
  "repeated_openings": {},
  "rhythm_signals": [],
  "rhythm_uniformity_candidate": false,
  "technical_parameter_or_list_paragraph": false,
  "interpretation": "节奏统计仅用于定位候选段落；CV、熵和句长均不存在适用于所有章节的理想值。"
}

**检测证据**
- #None [review] V81_LONG_SENTENCE_OUTLIER：128个汉字，8个标点分句，明显长于段内中位数；检查多层并列、嵌套条件和指代关系；可拆分为事实句与解释句，或将条件前置。若长句承载不可分割的定义/推导，可保留。

**事实保护锚点**
```json
{
  "numbers_with_units": [],
  "formulas": [],
  "citations": [],
  "references": [],
  "labels": [],
  "negative_or_exclusion_phrases": [],
  "scope_conditions": [
    {
      "kind": "scope",
      "value": "对于指节",
      "start": 19,
      "end": 23
    },
    {
      "kind": "scope",
      "value": "对于指尖",
      "start": 59,
      "end": 63
    },
    {
      "kind": "scope",
      "value": "对于手掌",
      "start": 112,
      "end": 116
    }
  ],
  "causal_relations": [],
  "claim_qualifiers": [],
  "result_polarity_terms": [],
  "acronyms": [],
  "technical_terms": [],
  "source_sentence_ids": [
    486,
    487
  ],
  "warnings": [
    "上述锚点是正则/词典提取候选，不是完整的事实语义表示。",
    "数字集合一致不代表数值与对象、单位、正负方向和比较关系保持一致。",
    "否定、条件、因果和限定词必须连同其作用对象一起核对。"
  ]
}
```

**范例库推荐策略（2—3条，按章节/语步过滤并做多样性重排）**
- **机制解释型 / DISCUSSION_MECHANISM_FROM_EVIDENCE**：从实验现象推导有边界的机制解释
  - 论证路径：关键现象 → 相关机制/结构 → 机制如何影响结果 → 证据边界
  - 节奏建议：观察句简短，机制解释句较长，证据边界简洁收束
  - 句法选择：现象作主语；机制作主语；条件前置
  - 原创槽位模板：这一现象主要出现在【阶段/条件】。结合【模型结构/物理过程】，可能与【机制】有关；从当前实验能够确认的是【直接证据】，而【更强机制判断】仍需额外验证。
  - 适用：解释性能差异；讨论模型行为；分析失败案例
  - 避免：缺少机制证据；把猜测包装成确定因果
  - 事实约束：区分观察、解释和推测
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CN_INFO_CONTROL_2024_SLIP（抽象策略，不是原文摘录）
- **约束驱动型 / DISCUSSION_SCOPE_BOUNDARY**：将局限与实验条件绑定，避免连续防御性否定
  - 论证路径：已验证对象/条件 → 结论适用范围 → 尚未覆盖的变量 → 对下一步实验的具体影响
  - 节奏建议：先给正向结论，再用一句限定范围，避免一段连续免责
  - 句法选择：结果作主语；条件前置；未来验证对象作句尾
  - 原创槽位模板：当前结果建立在【已测试对象/条件】之上，能够说明【已验证性质】。对于【未覆盖条件】，还需要补充【具体数据/实验】才能判断方法的适用程度。
  - 适用：讨论与结论中的研究边界
  - 避免：同一限制已在邻近段落充分交代
  - 事实约束：不删必要科学限定；不把未验证写成无效
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CAS_THESIS_GUIDELINE（抽象策略，不是原文摘录）
- **权衡分析型 / DISCUSSION_TRADEOFF**：呈现一个设计选择带来的收益与代价
  - 论证路径：优化目标A → 伴随变化B → 两者冲突来源 → 当前选择依据
  - 节奏建议：首句对照，第二句展开权衡，最后可简短交代决策依据
  - 句法选择：调整作主语；两个指标并列但句法不必完全对称；权衡关系作句尾
  - 原创槽位模板：该调整改善了【目标A】，同时也改变了【性质B】。这表明【设计因素】需要在【约束A】与【约束B】之间权衡；当前配置依据【实际优先级/任务要求】确定。
  - 适用：精度与速度权衡；覆盖率与分辨率权衡；性能与稳定性权衡
  - 避免：不存在真实权衡
  - 事实约束：必须有两侧证据，不凭空创造代价
  - 来源标识：CN_INFO_CONTROL_2024_SLIP, ZHANG_WANG_2025_SYNTAX_MOVES（抽象策略，不是原文摘录）

**旧版局部句式构式参考（精选，不是自动替换）**
- 方法句主语与语序变化：保义条件：区分设计目标与实际结果；保持方法归属、主动被动施事、输入输出、处理顺序。；衔接：前句已交代方法时可承接对象；避免连续使用“本文”或“通过”；必要时补回明确主语。
  - 技术对象为主语：【方法】对【输入】执行【操作】，得到【输出】。
  - 研究对象为主语：【研究对象】经【方法】处理后形成【输出】。
- 结果、解释和连接词变化：保义条件：维持原推论力度；相关性不能改写为因果，未作显著性检验不得添加显著。；衔接：如果前句已有完整数据，不重复复述；后句是解释时保留证据与推论之间的关系。
  - 数值直接陈述：【对象】的【指标】从【数值A】变为【数值B】。
  - 现象主题：【现象】主要出现在【实际阶段或区域】。

**来源说明**
- CAS_THESIS_GUIDELINE：中国科学院大学研究生学位论文撰写规范指导意见（Institutional thesis guideline，2021；public_guideline_reviewed）https://www.las.cas.cn/yjsjy2021/pyyxw/xwglgd2021/202112/t20211229_6329144.html
- CN_INFO_CONTROL_2024_SLIP：基于注意力机制和视触融合的机器人抓取滑动检测（信息与控制，2024；full_text_pdf_reviewed）https://xk.sia.cn/cn/article/pdf/preview/10.13976/j.cnki.xk.2023.2598.pdf
- CN_ROBOT_2021_STABLE_GRASP：基于视觉感知和触觉先验知识学习的机器人稳定抓取（机器人，2021；full_text_pdf_reviewed）https://robot.sia.cn/cn/article/pdf/preview/10.13973/j.cnki.robot.200040.pdf
- ZHANG_WANG_2025_SYNTAX_MOVES：The relationship of syntactic complexity and rhetorical move-steps in research article discussions: A comparative analysis of Chinese and native English writers（PLOS ONE，2025；open_access_full_text_reviewed_method_and_abstract）https://pmc.ncbi.nlm.nih.gov/articles/PMC12548863/

---

## 10. ff944305352aee12 · body/ch02_simulation_platform.tex:10–10
章节：欠驱动灵巧手仿真环境构建及曲面触觉阵列建模 / 仿真平台总体架构设计（method）
段落功能候选：describe_experimental_platform、describe_data_collection、describe_pipeline
编辑目标：增加句法骨架和主语变化、改善长短句节奏、明确方法动机、输入输出和变量含义

**前文语境**
- 平台以MuJoCo为动力学与接触计算核心\cite{todorov2012mujoco}，在此基础上补充机器人模型装配、欠驱动控制、触觉阵列生成和任务状态管理。
- 图\ref{fig:ch02_architecture}展示从模型配置到任务执行和数据导出的整体结构，后文依次说明各模块的实现依据与接口关系。

**待编辑完整段落（原始 TeX）**
为使机器人模型能够服务于不同操作任务，平台将资产装配、运行组件和环境接口分开组织，如图\ref{fig:ch02_architecture}所示。
资产层保存MuJoCo模型描述（MuJoCo Modeling Format，MJCF）、三角网格和配置文件；装配层读取机器人型号、底座和末端执行器描述，将不同部件组合为统一模型；运行层提供机械臂与手部控制器、触觉传感器和任务对象；环境接口负责复位、控制推进、观测读取和任务评价；应用侧调用环境接口执行脚本任务或批量采集。
表\ref{tab:ch02_modules}进一步归纳各模块的输入输出。
该结构将机器人本体与任务逻辑分离，使同一控制和触觉接口能够用于不同物体及操作任务。

**后文语境**
- 模型装配首先解决不同资产如何连接的问题。
- 机器人配置以名称选择已登记的机械臂、手部与底座，描述符进一步提供XML路径、安装位置、名称前缀、控制器工厂和触觉工厂。

**节奏与结构画像**
{
  "sentence_count": 4,
  "lengths_han": [
    42,
    115,
    14,
    39
  ],
  "mean_han": 52.5,
  "sd_han": 37.69,
  "cv_han": 0.7178,
  "min_han": 14,
  "max_han": 115,
  "p25_han": 32.75,
  "median_han": 40.5,
  "p75_han": 60.25,
  "adjacent_length_delta_mean": 66.33,
  "short_sentence_count": 1,
  "long_sentence_count": 1,
  "short_run_count": 0,
  "clause_counts": [
    3,
    7,
    1,
    2
  ],
  "long_sentence_outliers": [
    {
      "sentence_id": 235,
      "han": 115,
      "clause_count": 7,
      "text": "资产层保存MuJoCo模型描述（MuJoCoModelingFormat，MJCF）、三角网格和配置文件；装配层读取机器人型号、底座和末端执行器描述，将不同部件组合为统一模型；运行层提供机械臂与手部控制器、触觉传感器和任务对象；环境接口负责复位、控制推进、观测读取和任务评价；应用侧调用环境接口执行脚本任务或批量采集。"
    }
  ],
  "frame_coverage": 1.0,
  "frame_counts": {
    "目的": 1,
    "功能": 2,
    "主体执行动作": 1
  },
  "frame_top_share": 0.5,
  "frame_normalized_entropy": 0.9464,
  "repeated_openings": {},
  "rhythm_signals": [],
  "rhythm_uniformity_candidate": false,
  "technical_parameter_or_list_paragraph": false,
  "interpretation": "节奏统计仅用于定位候选段落；CV、熵和句长均不存在适用于所有章节的理想值。"
}

**检测证据**
- #None [review] V81_LONG_SENTENCE_OUTLIER：115个汉字，7个标点分句，明显长于段内中位数；检查多层并列、嵌套条件和指代关系；可拆分为事实句与解释句，或将条件前置。若长句承载不可分割的定义/推导，可保留。

**事实保护锚点**
```json
{
  "numbers_with_units": [],
  "formulas": [],
  "citations": [],
  "references": [
    {
      "kind": "reference",
      "value": "\\ref{fig:ch02_architecture}",
      "start": 43,
      "end": 70
    },
    {
      "kind": "reference",
      "value": "\\ref{tab:ch02_modules}",
      "start": 237,
      "end": 259
    }
  ],
  "labels": [],
  "negative_or_exclusion_phrases": [],
  "scope_conditions": [],
  "causal_relations": [],
  "claim_qualifiers": [],
  "result_polarity_terms": [],
  "acronyms": [
    {
      "kind": "acronym",
      "value": "MuJoCoModelingFormat",
      "start": 63,
      "end": 83
    },
    {
      "kind": "acronym",
      "value": "MJCF",
      "start": 84,
      "end": 88
    }
  ],
  "technical_terms": [
    {
      "kind": "technical_term",
      "value": "触觉传感器",
      "start": 150,
      "end": 155
    },
    {
      "kind": "technical_term",
      "value": "机械臂",
      "start": 140,
      "end": 143
    }
  ],
  "source_sentence_ids": [
    234,
    235,
    236,
    237
  ],
  "warnings": [
    "上述锚点是正则/词典提取候选，不是完整的事实语义表示。",
    "数字集合一致不代表数值与对象、单位、正负方向和比较关系保持一致。",
    "否定、条件、因果和限定词必须连同其作用对象一起核对。"
  ]
}
```

**范例库推荐策略（2—3条，按章节/语步过滤并做多样性重排）**
- **过程叙述型 / METHOD_INPUT_PROCESS_OUTPUT**：描述多阶段算法或系统数据流
  - 论证路径：输入与目标 → 阶段A处理 → 阶段间信息传递 → 阶段B输出 → 输出用途
  - 节奏建议：长句描述连续数据流，必要时将输出用途单独成句
  - 句法选择：输入作主语；中间表示作下一句主语；流程连接词少量使用
  - 原创槽位模板：系统以【输入】为起点，先由【模块A】获得【中间表示】；该表示随后送入【模块B】，完成【处理】，最终生成【输出】并用于【任务】。
  - 适用：算法流程；多模态融合；分层控制架构
  - 避免：模块之间并非顺序关系；并行分支被误写成串行
  - 事实约束：严格保持真实数据流与执行顺序
  - 来源标识：CN_INFO_CONTROL_2024_SLIP, AAS_2026_ADAPTIVE_FORCE_GRASP（抽象策略，不是原文摘录）
- **技术说明型 / METHOD_PLATFORM_SPECIFICATION**：交代机器人、传感器和平台配置而不写成设备清单
  - 论证路径：平台组成概述 → 关键设备的功能与安装关系 → 与实验变量相关的规格
  - 节奏建议：首句简洁列出系统构成，后续按任务相关性展开
  - 句法选择：平台作主语；设备作主语；功能和安装位置分句说明
  - 原创槽位模板：实验平台由【机器人/执行器】、【传感器】和【计算/控制单元】组成。其中，【设备A】负责【功能】，安装于【位置】；【设备B】用于【功能】，其【关键规格】为【数值】。
  - 适用：实验平台章节；实机验证设置
  - 避免：与复现实验无关的设备型号堆砌
  - 事实约束：规格和型号必须来自记录；不推断未提供的设备能力
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CN_INFO_CONTROL_2024_SLIP（抽象策略，不是原文摘录）
- **机制解释型 / METHOD_SENSOR_PHYSICAL_MEANING**：将传感器通道或阵列布局与物理意义联系起来
  - 论证路径：传感器结构 → 通道/位置含义 → 物理响应 → 算法如何利用该结构
  - 节奏建议：结构定义后用较长句解释物理意义，再用短句说明处理选择
  - 句法选择：传感器作主语；通道作主语；物理方向前置
  - 原创槽位模板：【传感器】包含【阵列/通道结构】，其中【通道A】表征【物理方向/属性】，而【通道B】反映【另一属性】。基于这种差异，后续处理分别对【数据部分】进行【操作】。
  - 适用：触觉阵列；多轴力传感器；多模态输入定义
  - 避免：通道的物理意义未经标定；把数据通道编号误写为真实物理量
  - 事实约束：区分仿真定义与硬件标定结果
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CN_INFO_CONTROL_2024_SLIP（抽象策略，不是原文摘录）

**旧版局部句式构式参考（精选，不是自动替换）**
- 递进、时间和顺序：保义条件：区分同时、先后、补充和范围扩展；不可制造步骤关系。；衔接：选择前句输出、主题或已知目标作为自然承接。
  - 时间衔接：【前置步骤】结束后，执行【下一步骤】。
  - 输出承接：【前步输出】用于【已有后续操作】。
- 主位推进与跨句衔接：保义条件：只沿真实技术关系推进；不可仅靠实体共现推断关系，指代必须唯一。；衔接：核对旧信息与新信息，必要时恢复明确名称或保留主题恒定。
  - 恒定主位：【同一技术对象】的【新增属性】为【事实】。
  - 线性推进：【前句输出】经【已有处理】得到【后续对象】。

**来源说明**
- AAS_2026_ADAPTIVE_FORCE_GRASP：基于“形态—感知—动作”仿生机理的机器人自适应力控抓取方法（自动化学报，2026；abstract_and_issue_metadata_reviewed）https://www.aas.net.cn/article/2026/5
- CN_INFO_CONTROL_2024_SLIP：基于注意力机制和视触融合的机器人抓取滑动检测（信息与控制，2024；full_text_pdf_reviewed）https://xk.sia.cn/cn/article/pdf/preview/10.13976/j.cnki.xk.2023.2598.pdf
- CN_ROBOT_2021_STABLE_GRASP：基于视觉感知和触觉先验知识学习的机器人稳定抓取（机器人，2021；full_text_pdf_reviewed）https://robot.sia.cn/cn/article/pdf/preview/10.13973/j.cnki.robot.200040.pdf

---

## 11. 0ac0359be89b21f3 · body/ch02_simulation_platform.tex:38–38
章节：欠驱动灵巧手仿真环境构建及曲面触觉阵列建模 / 仿真平台总体架构设计（method）
段落功能候选：describe_experimental_platform、connect_design_to_validation
编辑目标：增加句法骨架和主语变化、改善长短句节奏

**前文语境**
- 任务对象随后向同一模型描述加入桌面、物体、目标区域及相机等场景元素，触觉模块加入采样区域和传感器定义，最后编译为运行模型。
- 名称前缀和描述符中的地址约定用于建立部件、执行器和传感器之间的对应，避免上层程序依赖手工拼接后的固定数组下标。

**待编辑完整段落（原始 TeX）**
运行阶段采用Gymnasium风格的环境接口。
复位时分别重置控制器、触觉处理状态和任务初态，再构造初始观测；执行一步时，组合控制器先将动作转换为机械臂与手部执行器目标，环境推进配置数量的MuJoCo物理子步，再读取关节、末端、触觉及任务对象观测。
任务对象依据当前观测与仿真状态给出奖励、任务终止和成功信息，环境另外按步数上限给出截断标记。
奖励、成功和超时截断由此保留不同含义，记录程序可以分别保存它们，后续质量检查也能够追溯结束原因。

**后文语境**
- 控制与感知通过部件接口连接。
- 机械臂与手部命令由组合控制器统一接收，再分发至各自控制分支。

**节奏与结构画像**
{
  "sentence_count": 4,
  "lengths_han": [
    13,
    85,
    43,
    44
  ],
  "mean_han": 46.25,
  "sd_han": 25.61,
  "cv_han": 0.5537,
  "min_han": 13,
  "max_han": 85,
  "p25_han": 35.5,
  "median_han": 43.5,
  "p75_han": 54.25,
  "adjacent_length_delta_mean": 38.33,
  "short_sentence_count": 1,
  "long_sentence_count": 1,
  "short_run_count": 0,
  "clause_counts": [
    1,
    6,
    2,
    3
  ],
  "long_sentence_outliers": [
    {
      "sentence_id": 244,
      "han": 85,
      "clause_count": 6,
      "text": "复位时分别重置控制器、触觉处理状态和任务初态，再构造初始观测；执行一步时，组合控制器先将动作转换为机械臂与手部执行器目标，环境推进配置数量的MuJoCo物理子步，再读取关节、末端、触觉及任务对象观测。"
    }
  ],
  "frame_coverage": 0.75,
  "frame_counts": {
    "主体执行动作": 1,
    "顺序": 1,
    "并列": 1
  },
  "frame_top_share": 0.3333,
  "frame_normalized_entropy": 1.0,
  "repeated_openings": {},
  "rhythm_signals": [],
  "rhythm_uniformity_candidate": false,
  "technical_parameter_or_list_paragraph": false,
  "interpretation": "节奏统计仅用于定位候选段落；CV、熵和句长均不存在适用于所有章节的理想值。"
}

**检测证据**
- #None [review] V81_LONG_SENTENCE_OUTLIER：85个汉字，6个标点分句，明显长于段内中位数；检查多层并列、嵌套条件和指代关系；可拆分为事实句与解释句，或将条件前置。若长句承载不可分割的定义/推导，可保留。

**事实保护锚点**
```json
{
  "numbers_with_units": [],
  "formulas": [],
  "citations": [],
  "references": [],
  "labels": [],
  "negative_or_exclusion_phrases": [],
  "scope_conditions": [],
  "causal_relations": [],
  "claim_qualifiers": [],
  "result_polarity_terms": [
    {
      "kind": "result_polarity",
      "value": "任务对象依据当前观测与仿真状态给出奖励、任务终止和成功信息",
      "trigger": "成功",
      "start": 124,
      "end": 154
    },
    {
      "kind": "result_polarity",
      "value": "奖励、成功和超时截断由此保留不同含义",
      "trigger": "成功",
      "start": 171,
      "end": 190
    }
  ],
  "acronyms": [],
  "technical_terms": [
    {
      "kind": "technical_term",
      "value": "机械臂",
      "start": 73,
      "end": 76
    }
  ],
  "source_sentence_ids": [
    243,
    244,
    245,
    246
  ],
  "warnings": [
    "上述锚点是正则/词典提取候选，不是完整的事实语义表示。",
    "数字集合一致不代表数值与对象、单位、正负方向和比较关系保持一致。",
    "否定、条件、因果和限定词必须连同其作用对象一起核对。"
  ]
}
```

**范例库推荐策略（2—3条，按章节/语步过滤并做多样性重排）**
- **技术说明型 / METHOD_PLATFORM_SPECIFICATION**：交代机器人、传感器和平台配置而不写成设备清单
  - 论证路径：平台组成概述 → 关键设备的功能与安装关系 → 与实验变量相关的规格
  - 节奏建议：首句简洁列出系统构成，后续按任务相关性展开
  - 句法选择：平台作主语；设备作主语；功能和安装位置分句说明
  - 原创槽位模板：实验平台由【机器人/执行器】、【传感器】和【计算/控制单元】组成。其中，【设备A】负责【功能】，安装于【位置】；【设备B】用于【功能】，其【关键规格】为【数值】。
  - 适用：实验平台章节；实机验证设置
  - 避免：与复现实验无关的设备型号堆砌
  - 事实约束：规格和型号必须来自记录；不推断未提供的设备能力
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CN_INFO_CONTROL_2024_SLIP（抽象策略，不是原文摘录）
- **机制解释型 / METHOD_SENSOR_PHYSICAL_MEANING**：将传感器通道或阵列布局与物理意义联系起来
  - 论证路径：传感器结构 → 通道/位置含义 → 物理响应 → 算法如何利用该结构
  - 节奏建议：结构定义后用较长句解释物理意义，再用短句说明处理选择
  - 句法选择：传感器作主语；通道作主语；物理方向前置
  - 原创槽位模板：【传感器】包含【阵列/通道结构】，其中【通道A】表征【物理方向/属性】，而【通道B】反映【另一属性】。基于这种差异，后续处理分别对【数据部分】进行【操作】。
  - 适用：触觉阵列；多轴力传感器；多模态输入定义
  - 避免：通道的物理意义未经标定；把数据通道编号误写为真实物理量
  - 事实约束：区分仿真定义与硬件标定结果
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CN_INFO_CONTROL_2024_SLIP（抽象策略，不是原文摘录）
- **形式化解释型 / METHOD_FORMULA_VARIABLE_MEANING**：让公式、变量定义和物理含义形成完整说明
  - 论证路径：公式表达关系 → 逐一解释变量 → 说明变量在当前任务中的作用或单位
  - 节奏建议：公式后用短句定义核心变量，再用较长句解释变量关系
  - 句法选择：变量作主语；物理意义前置；必要时按公式出现顺序解释
  - 原创槽位模板：式中，【变量A】表示【物理量/状态】，用于描述【对象】；【变量B】对应【另一含义】，其取值由【测量/计算过程】确定。
  - 适用：公式后变量解释；指标定义；坐标变换
  - 避免：公式已有完整定义且重复解释；变量含义并未由原文明确
  - 事实约束：保留符号、上下标、单位和定义域
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CN_INFO_CONTROL_2024_SLIP（抽象策略，不是原文摘录）

**旧版局部句式构式参考（精选，不是自动替换）**
- 因果与动机关系：保义条件：相关性不等于因果；设计动机不等于已证明原因；保留原推论强度。；衔接：依据前句是否为条件、证据还是原因选择结构。
  - 原因前置：由于【已知原因】，【结果】。
  - 结果前置：【现象】源于【已有证据支持的原因】。
- 递进、时间和顺序：保义条件：区分同时、先后、补充和范围扩展；不可制造步骤关系。；衔接：选择前句输出、主题或已知目标作为自然承接。
  - 时间衔接：【前置步骤】结束后，执行【下一步骤】。
  - 输出承接：【前步输出】用于【已有后续操作】。

**来源说明**
- CN_INFO_CONTROL_2024_SLIP：基于注意力机制和视触融合的机器人抓取滑动检测（信息与控制，2024；full_text_pdf_reviewed）https://xk.sia.cn/cn/article/pdf/preview/10.13976/j.cnki.xk.2023.2598.pdf
- CN_ROBOT_2021_STABLE_GRASP：基于视觉感知和触觉先验知识学习的机器人稳定抓取（机器人，2021；full_text_pdf_reviewed）https://robot.sia.cn/cn/article/pdf/preview/10.13973/j.cnki.robot.200040.pdf

---

## 12. 92a4dc2e56b238e0 · body/ch02_simulation_platform.tex:114–114
章节：欠驱动灵巧手仿真环境构建及曲面触觉阵列建模 / 机械臂及欠驱动灵巧手模型构建（method）
段落功能候选：describe_experimental_platform、describe_data_collection、connect_design_to_validation
编辑目标：合并确认冗余的内容

**前文语境**
- 表\ref{tab:ch02_actuators}采用模型的SI单位约定：机械臂$k_p$单位为N$\cdot$m/rad，腱执行器$k_p$单位为N/m。
- 这些参数用于定义仿真中的名义驱动响应，腱力与关节力矩的关系由固定腱传动系数确定。

**待编辑完整段落（原始 TeX）**
手部采用刚体关节与固定腱传动描述欠驱动耦合，执行器通过腱长坐标同时作用于关联关节。
模型的机构、安装变换和皮肤几何分别保存在XML、URDF与STL资产中。
图\ref{fig:ch02_drive}同时展示机械臂关节链、手部关节及固定腱的耦合关系。
根据MJCF中root及Link1至Link7的body位姿递推，零位下J1/J2的世界坐标均为$(0,0,0.26066)$ m，J3/J4均为$(0,0,0.51666)$ m，J5/J6均为$(0,0,0.72666)$ m，J7为$(0,0,0.87066)$ m。
因此，图中将同一锚点的关节成组标注，保留各关节实际共享的空间位置。

**后文语境**
- 小节结尾或无可用后文

**节奏与结构画像**
{
  "sentence_count": 5,
  "lengths_han": [
    39,
    23,
    24,
    25,
    30
  ],
  "mean_han": 28.2,
  "sd_han": 5.91,
  "cv_han": 0.2097,
  "min_han": 23,
  "max_han": 39,
  "p25_han": 24.0,
  "median_han": 25,
  "p75_han": 30.0,
  "adjacent_length_delta_mean": 5.75,
  "short_sentence_count": 0,
  "long_sentence_count": 0,
  "short_run_count": 0,
  "clause_counts": [
    2,
    1,
    1,
    5,
    3
  ],
  "long_sentence_outliers": [],
  "frame_coverage": 1.0,
  "frame_counts": {
    "功能": 1,
    "并列": 1,
    "图表引介": 1,
    "依据手段": 1,
    "因果": 1
  },
  "frame_top_share": 0.2,
  "frame_normalized_entropy": 1.0,
  "repeated_openings": {},
  "rhythm_signals": [
    "句长分布集中且相邻长度变化较小"
  ],
  "rhythm_uniformity_candidate": false,
  "technical_parameter_or_list_paragraph": false,
  "interpretation": "节奏统计仅用于定位候选段落；CV、熵和句长均不存在适用于所有章节的理想值。"
}

**检测证据**
- #294 [review] M_NEAR：4-gram Jaccard=0.967；两句可能内容重复；核对新增信息、适用条件及必要引用后再决定是否合并。
- #295 [review] M_NEAR：4-gram Jaccard=1.000；两句可能内容重复；核对新增信息、适用条件及必要引用后再决定是否合并。

**事实保护锚点**
```json
{
  "numbers_with_units": [
    {
      "kind": "number",
      "value": "0",
      "start": 176,
      "end": 177
    },
    {
      "kind": "number",
      "value": "0",
      "start": 178,
      "end": 179
    },
    {
      "kind": "number",
      "value": "0.26066",
      "start": 180,
      "end": 187
    },
    {
      "kind": "number",
      "value": "0",
      "start": 201,
      "end": 202
    },
    {
      "kind": "number",
      "value": "0",
      "start": 203,
      "end": 204
    },
    {
      "kind": "number",
      "value": "0.51666",
      "start": 205,
      "end": 212
    },
    {
      "kind": "number",
      "value": "0",
      "start": 226,
      "end": 227
    },
    {
      "kind": "number",
      "value": "0",
      "start": 228,
      "end": 229
    },
    {
      "kind": "number",
      "value": "0.72666",
      "start": 230,
      "end": 237
    },
    {
      "kind": "number",
      "value": "0",
      "start": 247,
      "end": 248
    },
    {
      "kind": "number",
      "value": "0",
      "start": 249,
      "end": 250
    },
    {
      "kind": "number",
      "value": "0.87066",
      "start": 251,
      "end": 258
    }
  ],
  "formulas": [
    {
      "kind": "formula",
      "value": "$(0,0,0.26066)$",
      "start": 174,
      "end": 189
    },
    {
      "kind": "formula",
      "value": "$(0,0,0.51666)$",
      "start": 199,
      "end": 214
    },
    {
      "kind": "formula",
      "value": "$(0,0,0.72666)$",
      "start": 224,
      "end": 239
    },
    {
      "kind": "formula",
      "value": "$(0,0,0.87066)$",
      "start": 245,
      "end": 260
    }
  ],
  "citations": [],
  "references": [
    {
      "kind": "reference",
      "value": "\\ref{fig:ch02_drive}",
      "start": 80,
      "end": 100
    }
  ],
  "labels": [],
  "negative_or_exclusion_phrases": [],
  "scope_conditions": [],
  "causal_relations": [
    {
      "kind": "causal",
      "value": "因此",
      "trigger": "因此",
      "start": 179,
      "end": 182
    }
  ],
  "claim_qualifiers": [],
  "result_polarity_terms": [],
  "acronyms": [
    {
      "kind": "acronym",
      "value": "J3",
      "start": 156,
      "end": 158
    },
    {
      "kind": "acronym",
      "value": "J5",
      "start": 165,
      "end": 167
    }
  ],
  "technical_terms": [
    {
      "kind": "technical_term",
      "value": "机械臂",
      "start": 84,
      "end": 87
    }
  ],
  "source_sentence_ids": [
    291,
    292,
    293,
    294,
    295
  ],
  "warnings": [
    "上述锚点是正则/词典提取候选，不是完整的事实语义表示。",
    "数字集合一致不代表数值与对象、单位、正负方向和比较关系保持一致。",
    "否定、条件、因果和限定词必须连同其作用对象一起核对。"
  ]
}
```

**范例库推荐策略（2—3条，按章节/语步过滤并做多样性重排）**
- **过程叙述型 / METHOD_DATA_COLLECTION_PROTOCOL**：说明采集动作、同步关系、重复次数和样本组织
  - 论证路径：初始条件 → 采集触发 → 机器人动作/传感采集 → 结束条件 → 数据整理
  - 节奏建议：按真实时间顺序组织，避免每个动作都写成同长度短句
  - 句法选择：时间状语前置；数据作为主语；动作链合并
  - 原创槽位模板：采集前将【对象/设备】置于【初始条件】。当【触发事件】发生时，同步记录【数据A】与【数据B】；完成【动作/终止条件】后结束本次记录，并按【分组依据】整理样本。
  - 适用：示教数据生成；仿真/实机数据采集；数据集构建
  - 避免：采集流程不是严格顺序；缺少触发或停止记录
  - 事实约束：保留真实采样频率、次数和分组单位
  - 来源标识：CN_INFO_CONTROL_2024_SLIP, CN_ROBOT_2021_STABLE_GRASP（抽象策略，不是原文摘录）
- **技术说明型 / METHOD_PLATFORM_SPECIFICATION**：交代机器人、传感器和平台配置而不写成设备清单
  - 论证路径：平台组成概述 → 关键设备的功能与安装关系 → 与实验变量相关的规格
  - 节奏建议：首句简洁列出系统构成，后续按任务相关性展开
  - 句法选择：平台作主语；设备作主语；功能和安装位置分句说明
  - 原创槽位模板：实验平台由【机器人/执行器】、【传感器】和【计算/控制单元】组成。其中，【设备A】负责【功能】，安装于【位置】；【设备B】用于【功能】，其【关键规格】为【数值】。
  - 适用：实验平台章节；实机验证设置
  - 避免：与复现实验无关的设备型号堆砌
  - 事实约束：规格和型号必须来自记录；不推断未提供的设备能力
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CN_INFO_CONTROL_2024_SLIP（抽象策略，不是原文摘录）
- **证据先行型 / TRANSITION_METHOD_TO_EVIDENCE**：把方法说明自然转到相应验证问题
  - 论证路径：前段方法设计/机制 → 该设计需要验证的性质 → 实验安排
  - 节奏建议：过渡句简洁，不复述整段方法
  - 句法选择：设计作主语；目标性质前置；评价维度作句尾
  - 原创槽位模板：上述设计主要针对【具体问题】。为判断其是否改善【目标性质】，下面从【评价维度/实验条件】进行检验。
  - 适用：方法章节转实验章节；方法小节转验证小节
  - 避免：实验并非用于检验该设计；相邻段落已有清晰标题无需额外过渡
  - 事实约束：实验目的必须与实际实验设计一致
  - 来源标识：CN_INFO_CONTROL_2024_SLIP, CAS_THESIS_GUIDELINE（抽象策略，不是原文摘录）

**旧版局部句式构式参考（精选，不是自动替换）**
- 图表与证据分析：保义条件：引用和统计强度不变；无显著性检验不得宣称统计显著；不添加机制。；衔接：从图表中的具体趋势引出原有解释，避免全文数字重复。
  - 趋势聚焦：图【编号】显示【原有趋势】。
  - 关键值：【指标】在【条件】下为【实测值】，对应【原有比较】。
- 实验数据的技术含义：保义条件：解释限于指标定义和已有结果；不能由距离改善推导任务成功。；衔接：从数值陈述自然转入指标意义。
  - 实验数据的技术含义·1：【指标】由【数值A】变为【数值B】，其变化反映【该指标定义对应的性质】。
  - 实验数据的技术含义·2：在【已知评价空间】中，【指标变化】对应【可直接解释的差异】。

**来源说明**
- CAS_THESIS_GUIDELINE：中国科学院大学研究生学位论文撰写规范指导意见（Institutional thesis guideline，2021；public_guideline_reviewed）https://www.las.cas.cn/yjsjy2021/pyyxw/xwglgd2021/202112/t20211229_6329144.html
- CN_INFO_CONTROL_2024_SLIP：基于注意力机制和视触融合的机器人抓取滑动检测（信息与控制，2024；full_text_pdf_reviewed）https://xk.sia.cn/cn/article/pdf/preview/10.13976/j.cnki.xk.2023.2598.pdf
- CN_ROBOT_2021_STABLE_GRASP：基于视觉感知和触觉先验知识学习的机器人稳定抓取（机器人，2021；full_text_pdf_reviewed）https://robot.sia.cn/cn/article/pdf/preview/10.13973/j.cnki.robot.200040.pdf

---

## 13. 36426a10efe42b3e · body/ch02_simulation_platform.tex:300–300
章节：欠驱动灵巧手仿真环境构建及曲面触觉阵列建模 / 面向复杂手部曲面的触觉阵列建模（method）
段落功能候选：explain_design_rationale、connect_design_to_validation
编辑目标：增加句法骨架和主语变化、改善长短句节奏

**前文语境**
- 按当前网格与刚体局部变换静态复算，拇指的两个指节区域各有32个单元翻转，手掌112个单元均翻转，其余区域未触发，共176/712。
- 该计数描述当前构造规则对模型朝向的调整。

**待编辑完整段落（原始 TeX）**
每个采样点对应一个定向box site。
site的局部坐标系决定感知区域的长、宽和法向厚度，图\ref{fig:ch02_frame}展示了由相邻采样点构造坐标轴的过程：先由行列差分得到两条切线，再以叉积确定法向，最后利用采样点到刚体参考位置的方向判断法向朝向。
若法向背离参考外向，则同时翻转行切线和法向，使坐标系保持右手性。
其切向半宽分别依据列、行相邻距离设置：

**后文语境**
- 其中，$d_c,d_r$为对应方向可用相邻距离的最小值，$\gamma$为overlap系数，$h_{\min}$为最小半宽；法向半厚度$h_z$单独配置。
- 指定profile取$\gamma=1.25$、$h_{\min}=0.0005$~m、$h_z=0.004$~m，而传感器类默认厚度和overlap分别为0.0015~m和1.0。

**节奏与结构画像**
{
  "sentence_count": 4,
  "lengths_han": [
    11,
    81,
    29,
    17
  ],
  "mean_han": 34.5,
  "sd_han": 27.62,
  "cv_han": 0.8005,
  "min_han": 11,
  "max_han": 81,
  "p25_han": 15.5,
  "median_han": 23.0,
  "p75_han": 42.0,
  "adjacent_length_delta_mean": 44.67,
  "short_sentence_count": 2,
  "long_sentence_count": 1,
  "short_run_count": 0,
  "clause_counts": [
    1,
    4,
    3,
    1
  ],
  "long_sentence_outliers": [
    {
      "sentence_id": 392,
      "han": 81,
      "clause_count": 4,
      "text": "site的局部坐标系决定感知区域的长、宽和法向厚度，图展示了由相邻采样点构造坐标轴的过程：先由行列差分得到两条切线，再以叉积确定法向，最后利用采样点到刚体参考位置的方向判断法向朝向。"
    }
  ],
  "frame_coverage": 0.75,
  "frame_counts": {
    "顺序": 1,
    "条件推论": 1,
    "并列": 1
  },
  "frame_top_share": 0.3333,
  "frame_normalized_entropy": 1.0,
  "repeated_openings": {},
  "rhythm_signals": [],
  "rhythm_uniformity_candidate": false,
  "technical_parameter_or_list_paragraph": false,
  "interpretation": "节奏统计仅用于定位候选段落；CV、熵和句长均不存在适用于所有章节的理想值。"
}

**检测证据**
- #None [review] V81_LONG_SENTENCE_OUTLIER：81个汉字，4个标点分句，明显长于段内中位数；检查多层并列、嵌套条件和指代关系；可拆分为事实句与解释句，或将条件前置。若长句承载不可分割的定义/推导，可保留。

**事实保护锚点**
```json
{
  "numbers_with_units": [],
  "formulas": [],
  "citations": [],
  "references": [
    {
      "kind": "reference",
      "value": "\\ref{fig:ch02_frame}",
      "start": 48,
      "end": 68
    }
  ],
  "labels": [],
  "negative_or_exclusion_phrases": [],
  "scope_conditions": [],
  "causal_relations": [],
  "claim_qualifiers": [],
  "result_polarity_terms": [],
  "acronyms": [],
  "technical_terms": [],
  "source_sentence_ids": [
    391,
    392,
    393,
    394
  ],
  "warnings": [
    "上述锚点是正则/词典提取候选，不是完整的事实语义表示。",
    "数字集合一致不代表数值与对象、单位、正负方向和比较关系保持一致。",
    "否定、条件、因果和限定词必须连同其作用对象一起核对。"
  ]
}
```

**范例库推荐策略（2—3条，按章节/语步过滤并做多样性重排）**
- **机制解释型 / METHOD_RATIONALE_TO_MODULE**：解释模块为什么这样设计，而不是只列网络组件
  - 论证路径：待解决的信息/控制问题 → 设计选择 → 模块处理对象 → 输出如何进入后续环节
  - 节奏建议：第一句交代设计原因，第二句说明作用与接口
  - 句法选择：条件状语前置；模块作主语；输出结果作承接话题
  - 原创槽位模板：考虑到【数据/任务特征】，在【处理阶段】引入【模块/机制】。该模块针对【具体对象】提取/调整【信息】，所得结果用于【后续环节】。
  - 适用：网络结构说明；控制器设计；触觉特征处理
  - 避免：没有证据支持设计动机；重复图中已清楚展示的模块名称
  - 事实约束：说明实际输入输出；不虚构模块效果
  - 来源标识：CN_INFO_CONTROL_2024_SLIP, CN_ROBOT_2021_STABLE_GRASP（抽象策略，不是原文摘录）
- **过程叙述型 / METHOD_DATA_COLLECTION_PROTOCOL**：说明采集动作、同步关系、重复次数和样本组织
  - 论证路径：初始条件 → 采集触发 → 机器人动作/传感采集 → 结束条件 → 数据整理
  - 节奏建议：按真实时间顺序组织，避免每个动作都写成同长度短句
  - 句法选择：时间状语前置；数据作为主语；动作链合并
  - 原创槽位模板：采集前将【对象/设备】置于【初始条件】。当【触发事件】发生时，同步记录【数据A】与【数据B】；完成【动作/终止条件】后结束本次记录，并按【分组依据】整理样本。
  - 适用：示教数据生成；仿真/实机数据采集；数据集构建
  - 避免：采集流程不是严格顺序；缺少触发或停止记录
  - 事实约束：保留真实采样频率、次数和分组单位
  - 来源标识：CN_INFO_CONTROL_2024_SLIP, CN_ROBOT_2021_STABLE_GRASP（抽象策略，不是原文摘录）
- **形式化解释型 / METHOD_FORMULA_VARIABLE_MEANING**：让公式、变量定义和物理含义形成完整说明
  - 论证路径：公式表达关系 → 逐一解释变量 → 说明变量在当前任务中的作用或单位
  - 节奏建议：公式后用短句定义核心变量，再用较长句解释变量关系
  - 句法选择：变量作主语；物理意义前置；必要时按公式出现顺序解释
  - 原创槽位模板：式中，【变量A】表示【物理量/状态】，用于描述【对象】；【变量B】对应【另一含义】，其取值由【测量/计算过程】确定。
  - 适用：公式后变量解释；指标定义；坐标变换
  - 避免：公式已有完整定义且重复解释；变量含义并未由原文明确
  - 事实约束：保留符号、上下标、单位和定义域
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CN_INFO_CONTROL_2024_SLIP（抽象策略，不是原文摘录）

**旧版局部句式构式参考（精选，不是自动替换）**
- 递进、时间和顺序：保义条件：区分同时、先后、补充和范围扩展；不可制造步骤关系。；衔接：选择前句输出、主题或已知目标作为自然承接。
  - 时间衔接：【前置步骤】结束后，执行【下一步骤】。
  - 输出承接：【前步输出】用于【已有后续操作】。
- 枚举与段落结构：保义条件：算法步骤、贡献列表和明确分类可保留枚举；不得删除项目或改变顺序。；衔接：以真实的分类依据或前后依赖取代机械序号；无依赖时保留并列。
  - 流程推进：【阶段A】完成后，【阶段B】继续处理【对象】。
  - 功能分类：按【分类依据】，将【对象】划分为【类别】。

**来源说明**
- CN_INFO_CONTROL_2024_SLIP：基于注意力机制和视触融合的机器人抓取滑动检测（信息与控制，2024；full_text_pdf_reviewed）https://xk.sia.cn/cn/article/pdf/preview/10.13976/j.cnki.xk.2023.2598.pdf
- CN_ROBOT_2021_STABLE_GRASP：基于视觉感知和触觉先验知识学习的机器人稳定抓取（机器人，2021；full_text_pdf_reviewed）https://robot.sia.cn/cn/article/pdf/preview/10.13973/j.cnki.robot.200040.pdf

---

## 14. c3c112d0bb1a8064 · body/ch03_sections/data_quality.tex:124–124
章节：面向多任务操作的仿真专家示教生成及数据质量控制 / 示教轨迹质量审计及异常数据清理（method）
段落功能候选：explain_design_rationale、connect_design_to_validation
编辑目标：增加句法骨架和主语变化、改善长短句节奏

**前文语境**
- 小节开头或无可用前文

**待编辑完整段落（原始 TeX）**
数据质量检查围绕任务结果、字段结构、动作语义、时间连续性和来源关系展开。
任务结果反映操作是否完成，严格回放评价轨迹的承载与尾段稳定性；字段检查确保数组具有预期维度和数值类型；时间检查核对观测与动作的配对；来源检查则识别同一执行派生的窗口和重复记录。
各项检查共同决定数据适合用于何种分析或训练任务。
表\ref{tab:ch04_quality_gates}归纳了主要检查内容。

**后文语境**
- 主要字段的结构检查包括state、position\_action、ik\_action和sensor\_tactile，涉及数组形状、数据类型、有限性及触觉非负性；状态和动作的维度也须符合各自定义。
- 物体姿态以位置和四元数表示。

**节奏与结构画像**
{
  "sentence_count": 4,
  "lengths_han": [
    32,
    83,
    23,
    10
  ],
  "mean_han": 37,
  "sd_han": 27.69,
  "cv_han": 0.7483,
  "min_han": 10,
  "max_han": 83,
  "p25_han": 19.75,
  "median_han": 27.5,
  "p75_han": 44.75,
  "adjacent_length_delta_mean": 41.33,
  "short_sentence_count": 1,
  "long_sentence_count": 1,
  "short_run_count": 0,
  "clause_counts": [
    1,
    5,
    1,
    1
  ],
  "long_sentence_outliers": [
    {
      "sentence_id": 963,
      "han": 83,
      "clause_count": 5,
      "text": "任务结果反映操作是否完成，严格回放评价轨迹的承载与尾段稳定性；字段检查确保数组具有预期维度和数值类型；时间检查核对观测与动作的配对；来源检查则识别同一执行派生的窗口和重复记录。"
    }
  ],
  "frame_coverage": 0.5,
  "frame_counts": {
    "结果推论": 1,
    "功能": 1
  },
  "frame_top_share": 0.5,
  "frame_normalized_entropy": 1.0,
  "repeated_openings": {},
  "rhythm_signals": [],
  "rhythm_uniformity_candidate": false,
  "technical_parameter_or_list_paragraph": false,
  "interpretation": "节奏统计仅用于定位候选段落；CV、熵和句长均不存在适用于所有章节的理想值。"
}

**检测证据**
- #None [review] V81_LONG_SENTENCE_OUTLIER：83个汉字，5个标点分句，明显长于段内中位数；检查多层并列、嵌套条件和指代关系；可拆分为事实句与解释句，或将条件前置。若长句承载不可分割的定义/推导，可保留。

**事实保护锚点**
```json
{
  "numbers_with_units": [],
  "formulas": [],
  "citations": [],
  "references": [
    {
      "kind": "reference",
      "value": "\\ref{tab:ch04_quality_gates}",
      "start": 152,
      "end": 180
    }
  ],
  "labels": [],
  "negative_or_exclusion_phrases": [],
  "scope_conditions": [],
  "causal_relations": [],
  "claim_qualifiers": [],
  "result_polarity_terms": [],
  "acronyms": [],
  "technical_terms": [
    {
      "kind": "technical_term",
      "value": "严格回放",
      "start": 50,
      "end": 54
    }
  ],
  "source_sentence_ids": [
    962,
    963,
    964,
    965
  ],
  "warnings": [
    "上述锚点是正则/词典提取候选，不是完整的事实语义表示。",
    "数字集合一致不代表数值与对象、单位、正负方向和比较关系保持一致。",
    "否定、条件、因果和限定词必须连同其作用对象一起核对。"
  ]
}
```

**范例库推荐策略（2—3条，按章节/语步过滤并做多样性重排）**
- **机制解释型 / METHOD_RATIONALE_TO_MODULE**：解释模块为什么这样设计，而不是只列网络组件
  - 论证路径：待解决的信息/控制问题 → 设计选择 → 模块处理对象 → 输出如何进入后续环节
  - 节奏建议：第一句交代设计原因，第二句说明作用与接口
  - 句法选择：条件状语前置；模块作主语；输出结果作承接话题
  - 原创槽位模板：考虑到【数据/任务特征】，在【处理阶段】引入【模块/机制】。该模块针对【具体对象】提取/调整【信息】，所得结果用于【后续环节】。
  - 适用：网络结构说明；控制器设计；触觉特征处理
  - 避免：没有证据支持设计动机；重复图中已清楚展示的模块名称
  - 事实约束：说明实际输入输出；不虚构模块效果
  - 来源标识：CN_INFO_CONTROL_2024_SLIP, CN_ROBOT_2021_STABLE_GRASP（抽象策略，不是原文摘录）
- **过程叙述型 / METHOD_DATA_COLLECTION_PROTOCOL**：说明采集动作、同步关系、重复次数和样本组织
  - 论证路径：初始条件 → 采集触发 → 机器人动作/传感采集 → 结束条件 → 数据整理
  - 节奏建议：按真实时间顺序组织，避免每个动作都写成同长度短句
  - 句法选择：时间状语前置；数据作为主语；动作链合并
  - 原创槽位模板：采集前将【对象/设备】置于【初始条件】。当【触发事件】发生时，同步记录【数据A】与【数据B】；完成【动作/终止条件】后结束本次记录，并按【分组依据】整理样本。
  - 适用：示教数据生成；仿真/实机数据采集；数据集构建
  - 避免：采集流程不是严格顺序；缺少触发或停止记录
  - 事实约束：保留真实采样频率、次数和分组单位
  - 来源标识：CN_INFO_CONTROL_2024_SLIP, CN_ROBOT_2021_STABLE_GRASP（抽象策略，不是原文摘录）
- **形式化解释型 / METHOD_FORMULA_VARIABLE_MEANING**：让公式、变量定义和物理含义形成完整说明
  - 论证路径：公式表达关系 → 逐一解释变量 → 说明变量在当前任务中的作用或单位
  - 节奏建议：公式后用短句定义核心变量，再用较长句解释变量关系
  - 句法选择：变量作主语；物理意义前置；必要时按公式出现顺序解释
  - 原创槽位模板：式中，【变量A】表示【物理量/状态】，用于描述【对象】；【变量B】对应【另一含义】，其取值由【测量/计算过程】确定。
  - 适用：公式后变量解释；指标定义；坐标变换
  - 避免：公式已有完整定义且重复解释；变量含义并未由原文明确
  - 事实约束：保留符号、上下标、单位和定义域
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CN_INFO_CONTROL_2024_SLIP（抽象策略，不是原文摘录）

**旧版局部句式构式参考（精选，不是自动替换）**
- 平行分句的关系化组织：保义条件：并列不是错误；保持每项对应关系、并行/顺序和共同条件，不得擅自连接成流水线。；衔接：仅当原文存在依赖时采用输入输出链；否则按对象归类或保留平行。
  - 模块分工：【模块A】处理【对象A】；【模块B】承担【任务B】。
  - 共同功能：【对象集合】共同承担【已知功能】，各自处理【逐项对象】。
- 用途与功能的多样化表达：保义条件：用途不等于已成功实现；必要条件不等于充分条件；输入输出不可推断。；衔接：保持本段主题；后句继续解释模块时优先保留模块主语。
  - 功能前置：【功能】由【模块】承担。
  - 对象主题：【模块】的作用在于【具体功能】。

**来源说明**
- CN_INFO_CONTROL_2024_SLIP：基于注意力机制和视触融合的机器人抓取滑动检测（信息与控制，2024；full_text_pdf_reviewed）https://xk.sia.cn/cn/article/pdf/preview/10.13976/j.cnki.xk.2023.2598.pdf
- CN_ROBOT_2021_STABLE_GRASP：基于视觉感知和触觉先验知识学习的机器人稳定抓取（机器人，2021；full_text_pdf_reviewed）https://robot.sia.cn/cn/article/pdf/preview/10.13973/j.cnki.robot.200040.pdf

---

## 15. 700b1464e7aa6e74 · body/ch05_sections/section_5_2.tex:6–6
章节：真实—仿真触觉跨域重建中的潜变量映射及对抗优化 / 非配对条件下的触觉跨域重建问题定义（method）
段落功能候选：describe_experimental_platform、describe_data_collection、describe_pipeline
编辑目标：增加句法骨架和主语变化、改善长短句节奏、明确方法动机、输入输出和变量含义

**前文语境**
- 每个输入窗口包含四帧、每帧712个通道，输出保持相同帧序和通道排列。
- 重建目标为完整的$4\times712$非负响应，要求输出接近真实触觉的统计特征，同时保留输入的激活位置、幅值分布和短时序变化。

**待编辑完整段落（原始 TeX）**
跨域模型使用三类独立登记的数据。
Real表示真实灵巧手采集的触觉窗口，用于真实域表示学习，并提供GMM统计先验及伪配对的目标侧信息；Natural Sim表示机器人在自然任务中产生的仿真触觉，是Sim域表示学习的重要数据来源，也是最终需要转换的输入；Paired Sim则由真实触觉统计先验引导仿真物理探针生成，并与相应Real窗口按统计匹配关系组成伪配对，为两域潜变量映射提供监督。
三类数据的数量和用途见表\ref{tab:tactile_domain_roles}。

**后文语境**
- Real记录按采集会话（Session）组织，同一会话中的试次与窗口保留共同来源标识，训练与验证按会话划分，以区分不同采集会话的响应特征。
- 两集合分别包含5153和780个四帧窗口，每帧采用712维通道表示，并保留原记录的帧序和任务阶段。

**节奏与结构画像**
{
  "sentence_count": 3,
  "lengths_han": [
    15,
    132,
    12
  ],
  "mean_han": 53,
  "sd_han": 55.87,
  "cv_han": 1.0542,
  "min_han": 12,
  "max_han": 132,
  "p25_han": 13.5,
  "median_han": 15,
  "p75_han": 73.5,
  "adjacent_length_delta_mean": 118.5,
  "short_sentence_count": 2,
  "long_sentence_count": 1,
  "short_run_count": 0,
  "clause_counts": [
    1,
    9,
    1
  ],
  "long_sentence_outliers": [
    {
      "sentence_id": 1044,
      "han": 132,
      "clause_count": 9,
      "text": "Real表示真实灵巧手采集的触觉窗口，用于真实域表示学习，并提供GMM统计先验及伪配对的目标侧信息；NaturalSim表示机器人在自然任务中产生的仿真触觉，是Sim域表示学习的重要数据来源，也是最终需要转换的输入；PairedSim则由真实触觉统计先验引导仿真物理探针生成，并与相应Real窗口按统计匹配关系组成伪配对，为两域潜变量映射提供监督。"
    }
  ],
  "frame_coverage": 0.6667,
  "frame_counts": {
    "主体执行动作": 1,
    "组成": 1
  },
  "frame_top_share": 0.5,
  "frame_normalized_entropy": 1.0,
  "repeated_openings": {},
  "rhythm_signals": [],
  "rhythm_uniformity_candidate": false,
  "technical_parameter_or_list_paragraph": false,
  "interpretation": "节奏统计仅用于定位候选段落；CV、熵和句长均不存在适用于所有章节的理想值。"
}

**检测证据**
- #None [review] V81_LONG_SENTENCE_OUTLIER：132个汉字，9个标点分句，明显长于段内中位数；检查多层并列、嵌套条件和指代关系；可拆分为事实句与解释句，或将条件前置。若长句承载不可分割的定义/推导，可保留。

**事实保护锚点**
```json
{
  "numbers_with_units": [],
  "formulas": [],
  "citations": [],
  "references": [
    {
      "kind": "reference",
      "value": "\\ref{tab:tactile_domain_roles}",
      "start": 206,
      "end": 236
    }
  ],
  "labels": [],
  "negative_or_exclusion_phrases": [],
  "scope_conditions": [],
  "causal_relations": [],
  "claim_qualifiers": [],
  "result_polarity_terms": [],
  "acronyms": [],
  "technical_terms": [
    {
      "kind": "technical_term",
      "value": "潜变量映射",
      "start": 181,
      "end": 186
    },
    {
      "kind": "technical_term",
      "value": "仿真触觉",
      "start": 91,
      "end": 95
    },
    {
      "kind": "technical_term",
      "value": "真实触觉",
      "start": 136,
      "end": 140
    },
    {
      "kind": "technical_term",
      "value": "伪配对",
      "start": 57,
      "end": 60
    },
    {
      "kind": "technical_term",
      "value": "伪配对",
      "start": 174,
      "end": 177
    },
    {
      "kind": "technical_term",
      "value": "真实域",
      "start": 38,
      "end": 41
    }
  ],
  "source_sentence_ids": [
    1043,
    1044,
    1045
  ],
  "warnings": [
    "上述锚点是正则/词典提取候选，不是完整的事实语义表示。",
    "数字集合一致不代表数值与对象、单位、正负方向和比较关系保持一致。",
    "否定、条件、因果和限定词必须连同其作用对象一起核对。"
  ]
}
```

**范例库推荐策略（2—3条，按章节/语步过滤并做多样性重排）**
- **过程叙述型 / METHOD_INPUT_PROCESS_OUTPUT**：描述多阶段算法或系统数据流
  - 论证路径：输入与目标 → 阶段A处理 → 阶段间信息传递 → 阶段B输出 → 输出用途
  - 节奏建议：长句描述连续数据流，必要时将输出用途单独成句
  - 句法选择：输入作主语；中间表示作下一句主语；流程连接词少量使用
  - 原创槽位模板：系统以【输入】为起点，先由【模块A】获得【中间表示】；该表示随后送入【模块B】，完成【处理】，最终生成【输出】并用于【任务】。
  - 适用：算法流程；多模态融合；分层控制架构
  - 避免：模块之间并非顺序关系；并行分支被误写成串行
  - 事实约束：严格保持真实数据流与执行顺序
  - 来源标识：CN_INFO_CONTROL_2024_SLIP, AAS_2026_ADAPTIVE_FORCE_GRASP（抽象策略，不是原文摘录）
- **技术说明型 / METHOD_PLATFORM_SPECIFICATION**：交代机器人、传感器和平台配置而不写成设备清单
  - 论证路径：平台组成概述 → 关键设备的功能与安装关系 → 与实验变量相关的规格
  - 节奏建议：首句简洁列出系统构成，后续按任务相关性展开
  - 句法选择：平台作主语；设备作主语；功能和安装位置分句说明
  - 原创槽位模板：实验平台由【机器人/执行器】、【传感器】和【计算/控制单元】组成。其中，【设备A】负责【功能】，安装于【位置】；【设备B】用于【功能】，其【关键规格】为【数值】。
  - 适用：实验平台章节；实机验证设置
  - 避免：与复现实验无关的设备型号堆砌
  - 事实约束：规格和型号必须来自记录；不推断未提供的设备能力
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CN_INFO_CONTROL_2024_SLIP（抽象策略，不是原文摘录）
- **机制解释型 / METHOD_SENSOR_PHYSICAL_MEANING**：将传感器通道或阵列布局与物理意义联系起来
  - 论证路径：传感器结构 → 通道/位置含义 → 物理响应 → 算法如何利用该结构
  - 节奏建议：结构定义后用较长句解释物理意义，再用短句说明处理选择
  - 句法选择：传感器作主语；通道作主语；物理方向前置
  - 原创槽位模板：【传感器】包含【阵列/通道结构】，其中【通道A】表征【物理方向/属性】，而【通道B】反映【另一属性】。基于这种差异，后续处理分别对【数据部分】进行【操作】。
  - 适用：触觉阵列；多轴力传感器；多模态输入定义
  - 避免：通道的物理意义未经标定；把数据通道编号误写为真实物理量
  - 事实约束：区分仿真定义与硬件标定结果
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CN_INFO_CONTROL_2024_SLIP（抽象策略，不是原文摘录）

**旧版局部句式构式参考（精选，不是自动替换）**
- 平行分句的关系化组织：保义条件：并列不是错误；保持每项对应关系、并行/顺序和共同条件，不得擅自连接成流水线。；衔接：仅当原文存在依赖时采用输入输出链；否则按对象归类或保留平行。
  - 模块分工：【模块A】处理【对象A】；【模块B】承担【任务B】。
  - 共同功能：【对象集合】共同承担【已知功能】，各自处理【逐项对象】。
- 条件与约束表达：保义条件：必要、充分、排他、假设和已实现状态保持一致；不得把一般条件写成必要条件。；衔接：前句为条件来源时直接引用对应对象，后句的“此时”须有明确时间或状态。
  - 条件前置：当【条件】成立时，【实际操作或结论】。
  - 约束名词主题：【过程】的约束包括【实际条件】。

**来源说明**
- AAS_2026_ADAPTIVE_FORCE_GRASP：基于“形态—感知—动作”仿生机理的机器人自适应力控抓取方法（自动化学报，2026；abstract_and_issue_metadata_reviewed）https://www.aas.net.cn/article/2026/5
- CN_INFO_CONTROL_2024_SLIP：基于注意力机制和视触融合的机器人抓取滑动检测（信息与控制，2024；full_text_pdf_reviewed）https://xk.sia.cn/cn/article/pdf/preview/10.13976/j.cnki.xk.2023.2598.pdf
- CN_ROBOT_2021_STABLE_GRASP：基于视觉感知和触觉先验知识学习的机器人稳定抓取（机器人，2021；full_text_pdf_reviewed）https://robot.sia.cn/cn/article/pdf/preview/10.13973/j.cnki.robot.200040.pdf

---

## 16. e02bbcd70b5dc1c1 · body/ch05_sections/section_5_6.tex:7–7
章节：真实—仿真触觉跨域重建中的潜变量映射及对抗优化 / 初始潜变量映射结果及重建误差分析（results）
段落功能候选：interpret_parameter_trend
编辑目标：增加句法骨架和主语变化、改善长短句节奏、明确方法动机、输入输出和变量含义

**前文语境**
- 原始未转换仿真输入在11个实例上均未通过联合判据，表明固定分类器能够区分两域。
- 后续方案的比较结果见表\ref{tab:ch05_transfer_summary}。

**待编辑完整段落（原始 TeX）**
基础方案通过统计伪配对监督GRU Translator。
为改善自然任务输入上的重建分布，改进潜变量映射保持双域VAE与Real Decoder参数冻结，在原有伪配对目标上加入Natural Sim输入覆盖、Real潜变量分布矩及源Patch响应份额约束，分别用于纳入自然任务输入、约束映射后的潜变量统计，并保持源触觉区域间的响应关系。
下文在同一冻结分类器协议下比较这些方案。

**后文语境**
- 基础映射采用双域VAE和GRU Translator。
- 11个实例中，kNN同时满足BA和AUC要求；其余实例虽然BA均接近0.5，但AUC仍表现出排序差异。

**节奏与结构画像**
{
  "sentence_count": 3,
  "lengths_han": [
    13,
    97,
    19
  ],
  "mean_han": 43,
  "sd_han": 38.26,
  "cv_han": 0.8898,
  "min_han": 13,
  "max_han": 97,
  "p25_han": 16.0,
  "median_han": 19,
  "p75_han": 58.0,
  "adjacent_length_delta_mean": 81,
  "short_sentence_count": 1,
  "long_sentence_count": 1,
  "short_run_count": 0,
  "clause_counts": [
    1,
    5,
    1
  ],
  "long_sentence_outliers": [
    {
      "sentence_id": 1192,
      "han": 97,
      "clause_count": 5,
      "text": "为改善自然任务输入上的重建分布，改进潜变量映射保持双域VAE与RealDecoder参数冻结，在原有伪配对目标上加入NaturalSim输入覆盖、Real潜变量分布矩及源Patch响应份额约束，分别用于纳入自然任务输入、约束映射后的潜变量统计，并保持源触觉区域间的响应关系。"
    }
  ],
  "frame_coverage": 0.3333,
  "frame_counts": {
    "功能": 1
  },
  "frame_top_share": 1.0,
  "frame_normalized_entropy": 0.0,
  "repeated_openings": {},
  "rhythm_signals": [],
  "rhythm_uniformity_candidate": false,
  "technical_parameter_or_list_paragraph": false,
  "interpretation": "节奏统计仅用于定位候选段落；CV、熵和句长均不存在适用于所有章节的理想值。"
}

**检测证据**
- #None [review] V81_LONG_SENTENCE_OUTLIER：97个汉字，5个标点分句，明显长于段内中位数；检查多层并列、嵌套条件和指代关系；可拆分为事实句与解释句，或将条件前置。若长句承载不可分割的定义/推导，可保留。

**事实保护锚点**
```json
{
  "numbers_with_units": [],
  "formulas": [],
  "citations": [],
  "references": [],
  "labels": [],
  "negative_or_exclusion_phrases": [],
  "scope_conditions": [],
  "causal_relations": [],
  "claim_qualifiers": [
    {
      "kind": "qualifier",
      "value": "约",
      "start": 122,
      "end": 123
    },
    {
      "kind": "qualifier",
      "value": "约",
      "start": 138,
      "end": 139
    }
  ],
  "result_polarity_terms": [
    {
      "kind": "result_polarity",
      "value": "为改善自然任务输入上的重建分布",
      "trigger": "改善",
      "start": 27,
      "end": 43
    }
  ],
  "acronyms": [],
  "technical_terms": [
    {
      "kind": "technical_term",
      "value": "潜变量映射",
      "start": 46,
      "end": 51
    },
    {
      "kind": "technical_term",
      "value": "冻结分类器",
      "start": 171,
      "end": 176
    },
    {
      "kind": "technical_term",
      "value": "伪配对",
      "start": 8,
      "end": 11
    },
    {
      "kind": "technical_term",
      "value": "伪配对",
      "start": 78,
      "end": 81
    }
  ],
  "source_sentence_ids": [
    1191,
    1192,
    1193
  ],
  "warnings": [
    "上述锚点是正则/词典提取候选，不是完整的事实语义表示。",
    "数字集合一致不代表数值与对象、单位、正负方向和比较关系保持一致。",
    "否定、条件、因果和限定词必须连同其作用对象一起核对。"
  ]
}
```

**范例库推荐策略（2—3条，按章节/语步过滤并做多样性重排）**
- **机制解释型 / RESULT_TREND_AND_SELECTION**：解释趋势并说明最终配置选择依据
  - 论证路径：实验变量变化 → 指标趋势 → 关键拐点/饱和/退化 → 选择当前配置的理由
  - 节奏建议：趋势描述用长句，配置决策用短句收束
  - 句法选择：变量作主语；趋势作话题；条件从句后置
  - 原创槽位模板：随着【变量】增大，【指标】整体呈现【趋势】，但在【区间/条件】后变化趋缓（或出现反向变化）。综合【性能指标】与【资源/稳定性约束】，后续实验采用【配置】。
  - 适用：超参数分析；分辨率/序列长度/步数选择
  - 避免：只有单点数据却声称趋势；缺少选择依据
  - 事实约束：不从有限采样点外推连续规律
  - 来源标识：CN_INFO_CONTROL_2024_SLIP（抽象策略，不是原文摘录）
- **证据先行型 / RESULT_METRIC_COMPARISON**：报告定量变化并明确比较对象
  - 论证路径：对照方法/条件 → 指标变化 → 变化方向与幅度 → 对应实验含义
  - 节奏建议：数据句承载主要信息，后接较短解释句
  - 句法选择：对照条件前置；指标作主语；数值变化前置
  - 原创槽位模板：与【对照条件】相比，【当前方法/设置】的【指标】由【数值A】变化至【数值B】。这一差异反映了【指标所代表的具体性质】在当前条件下的变化。
  - 适用：基线比较；消融结果；跨条件评价
  - 避免：对照设置不公平或指标不可比
  - 事实约束：数值、单位、统计口径和方向不变
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CN_INFO_CONTROL_2024_SLIP, AAS_2026_ADAPTIVE_FORCE_GRASP（抽象策略，不是原文摘录）
- **权衡分析型 / RESULT_NEGATIVE_OR_MIXED**：如实呈现改善与退化并存的结果
  - 论证路径：指标A改善 → 指标B未改善/退化 → 两个指标分别对应的性质 → 对方法适用范围的解释
  - 节奏建议：转折对照句后补充解释，避免用连续免责句收尾
  - 句法选择：指标作主语；对照关系显化；解释句以性质作主语
  - 原创槽位模板：【设置】使【指标A】得到改善，但【指标B】同时出现【变化】。两项结果分别反映【性质A】和【性质B】，说明当前调整主要改变了【有证据支持的方面】。
  - 适用：负结果；多指标权衡；消融出现相反趋势
  - 避免：指标B并未真实退化；把随机波动写成确定机制
  - 事实约束：完整保留负结果和统计不确定性
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CN_INFO_CONTROL_2024_SLIP（抽象策略，不是原文摘录）

**旧版局部句式构式参考（精选，不是自动替换）**
- 主位推进与跨句衔接：保义条件：只沿真实技术关系推进；不可仅靠实体共现推断关系，指代必须唯一。；衔接：核对旧信息与新信息，必要时恢复明确名称或保留主题恒定。
  - 恒定主位：【同一技术对象】的【新增属性】为【事实】。
  - 线性推进：【前句输出】经【已有处理】得到【后续对象】。
- 平行分句的关系化组织：保义条件：并列不是错误；保持每项对应关系、并行/顺序和共同条件，不得擅自连接成流水线。；衔接：仅当原文存在依赖时采用输入输出链；否则按对象归类或保留平行。
  - 模块分工：【模块A】处理【对象A】；【模块B】承担【任务B】。
  - 共同功能：【对象集合】共同承担【已知功能】，各自处理【逐项对象】。

**来源说明**
- AAS_2026_ADAPTIVE_FORCE_GRASP：基于“形态—感知—动作”仿生机理的机器人自适应力控抓取方法（自动化学报，2026；abstract_and_issue_metadata_reviewed）https://www.aas.net.cn/article/2026/5
- CN_INFO_CONTROL_2024_SLIP：基于注意力机制和视触融合的机器人抓取滑动检测（信息与控制，2024；full_text_pdf_reviewed）https://xk.sia.cn/cn/article/pdf/preview/10.13976/j.cnki.xk.2023.2598.pdf
- CN_ROBOT_2021_STABLE_GRASP：基于视觉感知和触觉先验知识学习的机器人稳定抓取（机器人，2021；full_text_pdf_reviewed）https://robot.sia.cn/cn/article/pdf/preview/10.13973/j.cnki.robot.200040.pdf

---

## 17. e2e493ab0b939123 · body/ch06_sections/section_6_5_distribution_quality_and_input_preservation.tex:47–47
章节：真实—仿真触觉跨域重建中的潜变量映射及对抗优化 / 触觉分布质量及输入结构保持评价（results）
段落功能候选：report_quantitative_comparison
编辑目标：增加句法骨架和主语变化、改善长短句节奏、明确方法动机、输入输出和变量含义

**前文语境**
- 本节在每个Root内计算该量，再对Root等权平均。
- HSIC越高，表示生成结果与对应输入之间保留的统计关联越强。

**待编辑完整段落（原始 TeX）**
局部邻域的相互覆盖以精确率、召回率、密度和覆盖率四项指标（Precision、Recall、Density、Coverage，PRDC）衡量。
精确率关注生成点落入真实样本邻域的比例，召回率考察相反方向，即真实点落入生成样本邻域的比例；密度统计生成点覆盖的真实邻域数量，覆盖率则衡量最近生成邻居位于真实样本邻域内的比例。
邻域判定采用严格小于号；Coverage比较真实点到最近生成点的距离与该真实点的$k$近邻半径。
保持100次共同子样本及既定抽样比例，邻域规模取$k=3,5,10,20$，表\ref{tab:ch06_quality_dependency_comparison}列出$k=5$的结果。
在该组阶段对照中，初始单步输出的SWD最低；与未转换输入相比，Precision、Recall和Density较低，Coverage略高，反映边际距离与不同邻域指标的变化有所区别。

**后文语境**
- 为分析评价指标对不同退化形式的响应，本文构造三类同源负对照：Constant将所有输入映射为固定输出，RealDonor从真实样本中抽取输出，PairShuffle则打乱源输入与输出的配对关系。
- 三类对照的结果见表\ref{tab:ch06_quality_negative_controls}。

**节奏与结构画像**
{
  "sentence_count": 5,
  "lengths_han": [
    28,
    83,
    35,
    26,
    50
  ],
  "mean_han": 44.4,
  "sd_han": 21.06,
  "cv_han": 0.4743,
  "min_han": 26,
  "max_han": 83,
  "p25_han": 28.0,
  "median_han": 35,
  "p75_han": 50.0,
  "adjacent_length_delta_mean": 34,
  "short_sentence_count": 0,
  "long_sentence_count": 1,
  "short_run_count": 0,
  "clause_counts": [
    2,
    5,
    2,
    3,
    6
  ],
  "long_sentence_outliers": [
    {
      "sentence_id": 1362,
      "han": 83,
      "clause_count": 5,
      "text": "精确率关注生成点落入真实样本邻域的比例，召回率考察相反方向，即真实点落入生成样本邻域的比例；密度统计生成点覆盖的真实邻域数量，覆盖率则衡量最近生成邻居位于真实样本邻域内的比例。"
    }
  ],
  "frame_coverage": 0.6,
  "frame_counts": {
    "主体执行动作": 2,
    "条件推论": 1
  },
  "frame_top_share": 0.6667,
  "frame_normalized_entropy": 0.9183,
  "repeated_openings": {},
  "rhythm_signals": [],
  "rhythm_uniformity_candidate": false,
  "technical_parameter_or_list_paragraph": false,
  "interpretation": "节奏统计仅用于定位候选段落；CV、熵和句长均不存在适用于所有章节的理想值。"
}

**检测证据**
- #None [review] V81_LONG_SENTENCE_OUTLIER：83个汉字，5个标点分句，明显长于段内中位数；检查多层并列、嵌套条件和指代关系；可拆分为事实句与解释句，或将条件前置。若长句承载不可分割的定义/推导，可保留。

**事实保护锚点**
```json
{
  "numbers_with_units": [
    {
      "kind": "number",
      "value": "100次",
      "start": 212,
      "end": 216
    },
    {
      "kind": "number",
      "value": "3",
      "start": 237,
      "end": 238
    },
    {
      "kind": "number",
      "value": "5",
      "start": 239,
      "end": 240
    },
    {
      "kind": "number",
      "value": "10",
      "start": 241,
      "end": 243
    },
    {
      "kind": "number",
      "value": "20",
      "start": 244,
      "end": 246
    },
    {
      "kind": "number",
      "value": "5",
      "start": 298,
      "end": 299
    }
  ],
  "formulas": [
    {
      "kind": "formula",
      "value": "$k$",
      "start": 201,
      "end": 204
    },
    {
      "kind": "formula",
      "value": "$k=3,5,10,20$",
      "start": 234,
      "end": 247
    },
    {
      "kind": "formula",
      "value": "$k=5$",
      "start": 295,
      "end": 300
    }
  ],
  "citations": [],
  "references": [
    {
      "kind": "reference",
      "value": "\\ref{tab:ch06_quality_dependency_comparison}",
      "start": 249,
      "end": 293
    }
  ],
  "labels": [],
  "negative_or_exclusion_phrases": [],
  "scope_conditions": [],
  "causal_relations": [],
  "claim_qualifiers": [],
  "result_polarity_terms": [
    {
      "kind": "result_polarity",
      "value": "反映边际距离与不同邻域指标的变化有所区别",
      "trigger": "变化",
      "start": 309,
      "end": 329
    }
  ],
  "acronyms": [
    {
      "kind": "acronym",
      "value": "Precision",
      "start": 29,
      "end": 38
    },
    {
      "kind": "acronym",
      "value": "Recall",
      "start": 39,
      "end": 45
    },
    {
      "kind": "acronym",
      "value": "Density",
      "start": 46,
      "end": 53
    },
    {
      "kind": "acronym",
      "value": "Coverage",
      "start": 54,
      "end": 62
    },
    {
      "kind": "acronym",
      "value": "PRDC",
      "start": 63,
      "end": 67
    },
    {
      "kind": "acronym",
      "value": "Precision",
      "start": 271,
      "end": 280
    }
  ],
  "technical_terms": [],
  "source_sentence_ids": [
    1361,
    1362,
    1363,
    1364,
    1365
  ],
  "warnings": [
    "上述锚点是正则/词典提取候选，不是完整的事实语义表示。",
    "数字集合一致不代表数值与对象、单位、正负方向和比较关系保持一致。",
    "否定、条件、因果和限定词必须连同其作用对象一起核对。"
  ]
}
```

**范例库推荐策略（2—3条，按章节/语步过滤并做多样性重排）**
- **证据先行型 / RESULT_METRIC_COMPARISON**：报告定量变化并明确比较对象
  - 论证路径：对照方法/条件 → 指标变化 → 变化方向与幅度 → 对应实验含义
  - 节奏建议：数据句承载主要信息，后接较短解释句
  - 句法选择：对照条件前置；指标作主语；数值变化前置
  - 原创槽位模板：与【对照条件】相比，【当前方法/设置】的【指标】由【数值A】变化至【数值B】。这一差异反映了【指标所代表的具体性质】在当前条件下的变化。
  - 适用：基线比较；消融结果；跨条件评价
  - 避免：对照设置不公平或指标不可比
  - 事实约束：数值、单位、统计口径和方向不变
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CN_INFO_CONTROL_2024_SLIP, AAS_2026_ADAPTIVE_FORCE_GRASP（抽象策略，不是原文摘录）
- **机制解释型 / RESULT_TREND_AND_SELECTION**：解释趋势并说明最终配置选择依据
  - 论证路径：实验变量变化 → 指标趋势 → 关键拐点/饱和/退化 → 选择当前配置的理由
  - 节奏建议：趋势描述用长句，配置决策用短句收束
  - 句法选择：变量作主语；趋势作话题；条件从句后置
  - 原创槽位模板：随着【变量】增大，【指标】整体呈现【趋势】，但在【区间/条件】后变化趋缓（或出现反向变化）。综合【性能指标】与【资源/稳定性约束】，后续实验采用【配置】。
  - 适用：超参数分析；分辨率/序列长度/步数选择
  - 避免：只有单点数据却声称趋势；缺少选择依据
  - 事实约束：不从有限采样点外推连续规律
  - 来源标识：CN_INFO_CONTROL_2024_SLIP（抽象策略，不是原文摘录）
- **权衡分析型 / RESULT_NEGATIVE_OR_MIXED**：如实呈现改善与退化并存的结果
  - 论证路径：指标A改善 → 指标B未改善/退化 → 两个指标分别对应的性质 → 对方法适用范围的解释
  - 节奏建议：转折对照句后补充解释，避免用连续免责句收尾
  - 句法选择：指标作主语；对照关系显化；解释句以性质作主语
  - 原创槽位模板：【设置】使【指标A】得到改善，但【指标B】同时出现【变化】。两项结果分别反映【性质A】和【性质B】，说明当前调整主要改变了【有证据支持的方面】。
  - 适用：负结果；多指标权衡；消融出现相反趋势
  - 避免：指标B并未真实退化；把随机波动写成确定机制
  - 事实约束：完整保留负结果和统计不确定性
  - 来源标识：CN_ROBOT_2021_STABLE_GRASP, CN_INFO_CONTROL_2024_SLIP（抽象策略，不是原文摘录）

**旧版局部句式构式参考（精选，不是自动替换）**
- 转折、对比与权衡：保义条件：保留对照对象、比较指标及结论方向；没有权衡事实时不补造。；衔接：与前文共用参照时直接承接；转折保留真正差异。
  - 让步：尽管【事实A】，【事实B】仍然成立。
  - 双指标权衡：【指标A】改善的同时，【指标B】呈现【变化】。
- 主位推进与跨句衔接：保义条件：只沿真实技术关系推进；不可仅靠实体共现推断关系，指代必须唯一。；衔接：核对旧信息与新信息，必要时恢复明确名称或保留主题恒定。
  - 恒定主位：【同一技术对象】的【新增属性】为【事实】。
  - 线性推进：【前句输出】经【已有处理】得到【后续对象】。

**来源说明**
- AAS_2026_ADAPTIVE_FORCE_GRASP：基于“形态—感知—动作”仿生机理的机器人自适应力控抓取方法（自动化学报，2026；abstract_and_issue_metadata_reviewed）https://www.aas.net.cn/article/2026/5
- CN_INFO_CONTROL_2024_SLIP：基于注意力机制和视触融合的机器人抓取滑动检测（信息与控制，2024；full_text_pdf_reviewed）https://xk.sia.cn/cn/article/pdf/preview/10.13976/j.cnki.xk.2023.2598.pdf
- CN_ROBOT_2021_STABLE_GRASP：基于视觉感知和触觉先验知识学习的机器人稳定抓取（机器人，2021；full_text_pdf_reviewed）https://robot.sia.cn/cn/article/pdf/preview/10.13973/j.cnki.robot.200040.pdf

---

## 18. d55e018a597f64ee · body/ch07_conclusion.tex:13–13
章节：真实—仿真触觉跨域重建中的潜变量映射及对抗优化 / 本章小结（conclusion）
段落功能候选：derive_future_work
编辑目标：增加句法骨架和主语变化、改善长短句节奏

**前文语境**
- 触觉跨域重建的评价涵盖分布统计、局部样本覆盖、输入关系和跨会话稳定性。
- 这些性质共同描述完整观测的恢复情况。

**待编辑完整段落（原始 TeX）**
在物理对应方面，仿真触觉与实机触觉之间还需要建立可重复的验证条件。
后续可根据真实传感单元的位置、朝向和响应范围完善曲面阵列标定，并在实机上测量不同接触位置、载荷和材料条件下的触觉响应；再选取具有明确几何模型的物体，在仿真与实机中复现相同接触过程，统一物体初态、手部接近方向、接触位置、加载轨迹和采样时序，以逐步分析两域响应差异。

**后文语境**
- 抓取候选生成可扩大生成器种类、物体范围和初态覆盖。
- 在统一手型、搜索预算、物理参数及评价标准下，进一步比较候选质量、机械臂可达率、严格回放通过率和最终任务成功率，分析几何类别、驱动耦合和机械臂约束对生成与执行的影响。

**节奏与结构画像**
{
  "sentence_count": 2,
  "lengths_han": [
    31,
    120
  ],
  "mean_han": 75.5,
  "sd_han": 44.5,
  "cv_han": 0.5894,
  "min_han": 31,
  "max_han": 120,
  "p25_han": 53.25,
  "median_han": 75.5,
  "p75_han": 97.75,
  "adjacent_length_delta_mean": 89,
  "short_sentence_count": 0,
  "long_sentence_count": 1,
  "short_run_count": 0,
  "clause_counts": [
    2,
    6
  ],
  "long_sentence_outliers": [
    {
      "sentence_id": 1522,
      "han": 120,
      "clause_count": 6,
      "text": "后续可根据真实传感单元的位置、朝向和响应范围完善曲面阵列标定，并在实机上测量不同接触位置、载荷和材料条件下的触觉响应；再选取具有明确几何模型的物体，在仿真与实机中复现相同接触过程，统一物体初态、手部接近方向、接触位置、加载轨迹和采样时序，以逐步分析两域响应差异。"
    }
  ],
  "frame_coverage": 1.0,
  "frame_counts": {
    "条件推论": 1,
    "属性判断": 1
  },
  "frame_top_share": 0.5,
  "frame_normalized_entropy": 1.0,
  "repeated_openings": {},
  "rhythm_signals": [],
  "rhythm_uniformity_candidate": false,
  "technical_parameter_or_list_paragraph": false,
  "interpretation": "节奏统计仅用于定位候选段落；CV、熵和句长均不存在适用于所有章节的理想值。"
}

**检测证据**
- #None [review] V81_LONG_SENTENCE_OUTLIER：120个汉字，6个标点分句，明显长于段内中位数；检查多层并列、嵌套条件和指代关系；可拆分为事实句与解释句，或将条件前置。若长句承载不可分割的定义/推导，可保留。

**事实保护锚点**
```json
{
  "numbers_with_units": [],
  "formulas": [],
  "citations": [],
  "references": [],
  "labels": [],
  "negative_or_exclusion_phrases": [],
  "scope_conditions": [
    {
      "kind": "scope",
      "value": "在实机上测量不同接触位置、载荷和材料条件下",
      "start": 66,
      "end": 87
    }
  ],
  "causal_relations": [],
  "claim_qualifiers": [],
  "result_polarity_terms": [],
  "acronyms": [],
  "technical_terms": [
    {
      "kind": "technical_term",
      "value": "触觉响应",
      "start": 88,
      "end": 92
    },
    {
      "kind": "technical_term",
      "value": "仿真触觉",
      "start": 8,
      "end": 12
    }
  ],
  "source_sentence_ids": [
    1521,
    1522
  ],
  "warnings": [
    "上述锚点是正则/词典提取候选，不是完整的事实语义表示。",
    "数字集合一致不代表数值与对象、单位、正负方向和比较关系保持一致。",
    "否定、条件、因果和限定词必须连同其作用对象一起核对。"
  ]
}
```

**范例库推荐策略（2—3条，按章节/语步过滤并做多样性重排）**
- **约束驱动型 / CONCLUSION_FUTURE_FROM_LIMITATION**：从真实局限推出具体后续研究方向
  - 论证路径：当前限制 → 受影响的能力/场景 → 下一步需要补充的验证或技术
  - 节奏建议：一到两句，具体指出变量和工作，不堆叠宏大愿景
  - 句法选择：当前研究作主语；目标场景前置；后续任务作句尾
  - 原创槽位模板：当前研究主要覆盖【已验证范围】；若要扩展至【目标场景】，还需解决【具体约束】，并通过【可执行验证】评估其影响。
  - 适用：展望章节
  - 避免：未来方向与当前研究无关
  - 事实约束：不承诺尚无计划的成果
  - 来源标识：CJIG_2026_DEXTEROUS_HAND_SURVEY, CAS_THESIS_GUIDELINE（抽象策略，不是原文摘录）
- **证据先行型 / CONCLUSION_EVIDENCE_SYNTHESIS**：把研究贡献与对应证据连接起来，避免逐章复述
  - 论证路径：研究目标回扣 → 方法贡献概括 → 关键证据 → 可支持的结论
  - 节奏建议：概括句后给证据，最后一句收束应用意义
  - 句法选择：研究目标前置；方法作主语；结果作主语
  - 原创槽位模板：围绕【研究目标】，本文构建/提出了【方法或系统】。在【验证条件】下，【关键结果】说明该方法能够【已验证能力】，为【限定任务】提供了【具体价值】。
  - 适用：结论章节总结主要工作
  - 避免：贡献尚未在正文验证；只是重复摘要
  - 事实约束：结论与实验数据一一对应
  - 来源标识：CAS_THESIS_GUIDELINE, CN_ROBOT_2021_STABLE_GRASP（抽象策略，不是原文摘录）

**旧版局部句式构式参考（精选，不是自动替换）**
- 条件与约束表达：保义条件：必要、充分、排他、假设和已实现状态保持一致；不得把一般条件写成必要条件。；衔接：前句为条件来源时直接引用对应对象，后句的“此时”须有明确时间或状态。
  - 条件前置：当【条件】成立时，【实际操作或结论】。
  - 约束名词主题：【过程】的约束包括【实际条件】。
- 用途与功能的多样化表达：保义条件：用途不等于已成功实现；必要条件不等于充分条件；输入输出不可推断。；衔接：保持本段主题；后句继续解释模块时优先保留模块主语。
  - 功能前置：【功能】由【模块】承担。
  - 对象主题：【模块】的作用在于【具体功能】。

**来源说明**
- CAS_THESIS_GUIDELINE：中国科学院大学研究生学位论文撰写规范指导意见（Institutional thesis guideline，2021；public_guideline_reviewed）https://www.las.cas.cn/yjsjy2021/pyyxw/xwglgd2021/202112/t20211229_6329144.html
- CJIG_2026_DEXTEROUS_HAND_SURVEY：机器人灵巧手：迈向通用操作的关键技术（中国图象图形学报，2026；abstract_and_issue_metadata_reviewed）https://cjig.cn/zh/issue/2026/6/
- CN_ROBOT_2021_STABLE_GRASP：基于视觉感知和触觉先验知识学习的机器人稳定抓取（机器人，2021；full_text_pdf_reviewed）https://robot.sia.cn/cn/article/pdf/preview/10.13973/j.cnki.robot.200040.pdf

---

## 19. eec85f9de432d92a · body/ch07_conclusion.tex:17–17
章节：真实—仿真触觉跨域重建中的潜变量映射及对抗优化 / 本章小结（conclusion）
段落功能候选：derive_future_work
编辑目标：增加句法骨架和主语变化、改善长短句节奏、明确方法动机、输入输出和变量含义

**前文语境**
- 在统一手型、搜索预算、物理参数及评价标准下，进一步比较候选质量、机械臂可达率、严格回放通过率和最终任务成功率，分析几何类别、驱动耦合和机械臂约束对生成与执行的影响。
- 数据生成方面，可按物体、初态及来源组分层检查现有轨迹，将数值、时序和回放检查逐步覆盖到更多记录，并将Episode、Root和Session之间的来源关系与派生窗口关联，以支持更严格的独立来源划分。

**待编辑完整段落（原始 TeX）**
触觉跨域重建可在已有七方法对照基础上扩大真实Session、仿真Root和独立初态范围，进一步比较多候选伪配对、软分配监督及连续映射。
共享初始化后的幅值失配和自由读出的重尾现象，还需结合条件Mask、潜变量支持范围及输出幅值约束分析。
未来对照应统一参数规模和训练预算，并采用多个随机种子；评价则同时关注SWD、MMD、PRDC、输入依赖、空间响应和帧间变化，并将离线指标与实机接触任务联系起来，最终检验重建触觉对接触状态判断和操作控制的实际作用。

**后文语境**
- 小节结尾或无可用后文

**节奏与结构画像**
{
  "sentence_count": 3,
  "lengths_han": [
    52,
    43,
    87
  ],
  "mean_han": 60.67,
  "sd_han": 18.98,
  "cv_han": 0.3128,
  "min_han": 43,
  "max_han": 87,
  "p25_han": 47.5,
  "median_han": 52,
  "p75_han": 69.5,
  "adjacent_length_delta_mean": 26.5,
  "short_sentence_count": 0,
  "long_sentence_count": 1,
  "short_run_count": 0,
  "clause_counts": [
    2,
    2,
    5
  ],
  "long_sentence_outliers": [
    {
      "sentence_id": 1528,
      "han": 87,
      "clause_count": 5,
      "text": "未来对照应统一参数规模和训练预算，并采用多个随机种子；评价则同时关注SWD、MMD、PRDC、输入依赖、空间响应和帧间变化，并将离线指标与实机接触任务联系起来，最终检验重建触觉对接触状态判断和操作控制的实际作用。"
    }
  ],
  "frame_coverage": 0.3333,
  "frame_counts": {
    "主体执行动作": 1
  },
  "frame_top_share": 1.0,
  "frame_normalized_entropy": 0.0,
  "repeated_openings": {},
  "rhythm_signals": [],
  "rhythm_uniformity_candidate": false,
  "technical_parameter_or_list_paragraph": false,
  "interpretation": "节奏统计仅用于定位候选段落；CV、熵和句长均不存在适用于所有章节的理想值。"
}

**检测证据**
- #None [review] V81_LONG_SENTENCE_OUTLIER：87个汉字，5个标点分句，明显长于段内中位数；检查多层并列、嵌套条件和指代关系；可拆分为事实句与解释句，或将条件前置。若长句承载不可分割的定义/推导，可保留。

**事实保护锚点**
```json
{
  "numbers_with_units": [],
  "formulas": [],
  "citations": [],
  "references": [],
  "labels": [],
  "negative_or_exclusion_phrases": [],
  "scope_conditions": [],
  "causal_relations": [],
  "claim_qualifiers": [
    {
      "kind": "qualifier",
      "value": "约",
      "start": 113,
      "end": 114
    }
  ],
  "result_polarity_terms": [
    {
      "kind": "result_polarity",
      "value": "评价则同时关注SWD、MMD、PRDC、输入依赖、空间响应和帧间变化",
      "trigger": "变化",
      "start": 146,
      "end": 180
    }
  ],
  "acronyms": [
    {
      "kind": "acronym",
      "value": "MMD",
      "start": 157,
      "end": 160
    },
    {
      "kind": "acronym",
      "value": "PRDC",
      "start": 161,
      "end": 165
    }
  ],
  "technical_terms": [
    {
      "kind": "technical_term",
      "value": "触觉跨域重建",
      "start": 0,
      "end": 6
    },
    {
      "kind": "technical_term",
      "value": "伪配对",
      "start": 52,
      "end": 55
    }
  ],
  "source_sentence_ids": [
    1526,
    1527,
    1528
  ],
  "warnings": [
    "上述锚点是正则/词典提取候选，不是完整的事实语义表示。",
    "数字集合一致不代表数值与对象、单位、正负方向和比较关系保持一致。",
    "否定、条件、因果和限定词必须连同其作用对象一起核对。"
  ]
}
```

**范例库推荐策略（2—3条，按章节/语步过滤并做多样性重排）**
- **证据先行型 / CONCLUSION_EVIDENCE_SYNTHESIS**：把研究贡献与对应证据连接起来，避免逐章复述
  - 论证路径：研究目标回扣 → 方法贡献概括 → 关键证据 → 可支持的结论
  - 节奏建议：概括句后给证据，最后一句收束应用意义
  - 句法选择：研究目标前置；方法作主语；结果作主语
  - 原创槽位模板：围绕【研究目标】，本文构建/提出了【方法或系统】。在【验证条件】下，【关键结果】说明该方法能够【已验证能力】，为【限定任务】提供了【具体价值】。
  - 适用：结论章节总结主要工作
  - 避免：贡献尚未在正文验证；只是重复摘要
  - 事实约束：结论与实验数据一一对应
  - 来源标识：CAS_THESIS_GUIDELINE, CN_ROBOT_2021_STABLE_GRASP（抽象策略，不是原文摘录）
- **约束驱动型 / CONCLUSION_FUTURE_FROM_LIMITATION**：从真实局限推出具体后续研究方向
  - 论证路径：当前限制 → 受影响的能力/场景 → 下一步需要补充的验证或技术
  - 节奏建议：一到两句，具体指出变量和工作，不堆叠宏大愿景
  - 句法选择：当前研究作主语；目标场景前置；后续任务作句尾
  - 原创槽位模板：当前研究主要覆盖【已验证范围】；若要扩展至【目标场景】，还需解决【具体约束】，并通过【可执行验证】评估其影响。
  - 适用：展望章节
  - 避免：未来方向与当前研究无关
  - 事实约束：不承诺尚无计划的成果
  - 来源标识：CJIG_2026_DEXTEROUS_HAND_SURVEY, CAS_THESIS_GUIDELINE（抽象策略，不是原文摘录）

**旧版局部句式构式参考（精选，不是自动替换）**
- 递进、时间和顺序：保义条件：区分同时、先后、补充和范围扩展；不可制造步骤关系。；衔接：选择前句输出、主题或已知目标作为自然承接。
  - 时间衔接：【前置步骤】结束后，执行【下一步骤】。
  - 输出承接：【前步输出】用于【已有后续操作】。
- 平行分句的关系化组织：保义条件：并列不是错误；保持每项对应关系、并行/顺序和共同条件，不得擅自连接成流水线。；衔接：仅当原文存在依赖时采用输入输出链；否则按对象归类或保留平行。
  - 模块分工：【模块A】处理【对象A】；【模块B】承担【任务B】。
  - 共同功能：【对象集合】共同承担【已知功能】，各自处理【逐项对象】。

**来源说明**
- CAS_THESIS_GUIDELINE：中国科学院大学研究生学位论文撰写规范指导意见（Institutional thesis guideline，2021；public_guideline_reviewed）https://www.las.cas.cn/yjsjy2021/pyyxw/xwglgd2021/202112/t20211229_6329144.html
- CJIG_2026_DEXTEROUS_HAND_SURVEY：机器人灵巧手：迈向通用操作的关键技术（中国图象图形学报，2026；abstract_and_issue_metadata_reviewed）https://cjig.cn/zh/issue/2026/6/
- CN_ROBOT_2021_STABLE_GRASP：基于视觉感知和触觉先验知识学习的机器人稳定抓取（机器人，2021；full_text_pdf_reviewed）https://robot.sia.cn/cn/article/pdf/preview/10.13973/j.cnki.robot.200040.pdf

---
