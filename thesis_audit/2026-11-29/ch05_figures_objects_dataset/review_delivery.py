from pathlib import Path
import json,csv,re,hashlib,difflib,sys,zipfile
R=Path('/home/zmy/dex_hand_project');D=Path(__file__).parent;sys.path.insert(0,str(R/'thesis/.tools/python'));import pymupdf
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();wc=json.loads((D/'wordcount/THESIS_WORD_COUNT.json').read_text());base=json.loads((D/'baseline.json').read_text());changed={p:{'before':v,'after':sha(R/p)} for p,v in base.items() if sha(R/p)!=v};unchanged={p:v for p,v in base.items() if p not in changed};before=D/'before';diff=''
for p in changed:diff+=''.join(difflib.unified_diff((before/p).read_text().splitlines(True),(R/p).read_text().splitlines(True),fromfile='before/'+p,tofile='after/'+p))
(D/'changes.diff').write_text(diff)
active=wc['actual_include_graph']['files'];texts={p:re.sub(r'(?<!\\)%[^\n]*','',(R/p).read_text()) for p in active};joined='\n'.join(texts.values());labels=re.findall(r'\\label\{([^}]+)\}',joined);refs=re.findall(r'\\(?:ref|eqref|pageref)\{([^}]+)\}',joined);bib=(R/'thesis/reference.bib').read_text();keys=set(re.findall(r'@\w+\{([^,]+)',bib));cites=[v.strip() for x in re.findall(r'\\cite\w*(?:\[[^]]*\])*\{([^}]+)\}',joined) for v in x.split(',')]
aux='\n'.join(p.read_text(errors='replace') for p in (D/'build').rglob('*.aux'));numbers={k:(n,pg) for k,n,pg in re.findall(r'\\newlabel\{([^}]+)\}\{\{([^}]+)\}\{([^}]+)\}',aux)}
figures=[('object_catalog_current_100','fig:ch03_object_catalog'),('object_selection_statistics','fig:ch03_object_selection_stats'),('collection_target_progress','fig:ch04_collection_progress'),('gmm_prior_dictionary_evidence','fig:ch05_gmm_physical_pipeline'),('gmm_candidate_recorded_selection','fig:ch05_gmm_candidate_selection'),('dual_vae_temporal_conditional','fig:ch05_dual_vae'),('translator_gradient_training_deployment','fig:ch05_translator_paths'),('frozen_validation_protocol_and_instances','fig:ch05_c0_validation_protocol')]
(D/'FIGURE_INVENTORY.md').write_text('# 图稿清单\n\n五张第五章原图全部替换；第三章新增两图，第四章新增一图。所有图有PDF、SVG及PNG版本。\n\n|图号|正文页|资产|来源|\n|---|---|---|---|\n'+''.join(f'|{numbers.get(label,("UNKNOWN","UNKNOWN"))[0]}|{numbers.get(label,("UNKNOWN","UNKNOWN"))[1]}|thesis/figures/ch05_revision_20261129/{name}.pdf|'+('ch05_figures_sources.json' if 'ch05_' in label else 'objects_and_progress_sources.json')+'|\n' for name,label in figures)+'\n模型图是几何投影，非实机照片；GMM密度为冻结统计参数的静态求值，不是重新拟合。候选评分来自train_000保存记录；VAE和Translator为源码结构图，未执行模型。评价图读取既有Validation标量CSV，不读取预测或Test/Holdout数组。\n')
# Exact registered geometry score-version audit.
c=json.loads((R/'configs/underactuated_top100_v2.json').read_text());scorechecks=[]
for o in c['objects']:
 g=o['geometry'];a=.25*g['shape_regularity']+.25*g['power_grasp_suitability']+.30*g['size_compatibility']+.20*g['rotational_symmetry'];b=.26*g['shape_regularity']+.26*g['power_grasp_suitability']+.30*g['size_compatibility']+.18*g['rotational_symmetry'];scorechecks.append({'object_id':o['object_id'],'registered':g['geometry_prior'],'old_formula_abs_error':abs(a-g['geometry_prior']),'new_formula_abs_error':abs(b-g['geometry_prior']),'matched':'old' if abs(a-g['geometry_prior'])<1e-10 else 'new' if abs(b-g['geometry_prior'])<1e-10 else 'UNKNOWN'})
(D/'score_version_check.json').write_text(json.dumps(scorechecks,ensure_ascii=False,indent=2))
(D/'EVIDENCE_MAP.md').write_text('''# 证据与版本对应

|补充内容|直接来源|核对范围|
|---|---|---|
|100物体来源与指标|configs/underactuated_top100_v2.json；source/grasping/affordance.py；tools/rank_underactuated_candidates.py|100条实际记录、几何字段、类别、替换字典；未重新选物体或验证抓取|
|旧评分公式|Git f54aea6:source/grasping/affordance.py（副本sources/affordance_f54aea6.py）|旧权重0.25/0.25/0.30/0.20，与92条登记数值一致|
|8项替换评分|当前affordance.py及配置replacements|新权重0.26/0.26/0.30/0.18，与8条登记一致；非统一重排；1项低于配置门槛|
|合作采集目标|用户本轮确认1000小时是目标未完成；生产配置的五任务配额；storage_recheck历史合同|项目名称未提供，不添加合作方名称或合同验收声明|
|实际规模|outputs/storage_recheck_2026-11-24/inventory.json及REPORT.md；collection_quality_audit_20261125/task_distribution.csv|summary时间2026-11-18；107773条、745.138569可计入小时，非实时数据库或全量数据认证|
|GMM与字典图|ch05_figures_sources.json列示的GMM参数、Paired Train及dictionary_responses|仅现有Train与字典；直接核对sensor_metadata的Patch切片，不从名字猜维度|
|候选图|inverse_gmm_train_000.json与inverse_attempts.csv|47个分量展示前12项与Top-5；实际三个候选均失败，保留拒收|
|双域VAE与Translator结构|C3/code/models.py及第五章已核验公式|独立参数、BOS/Mask条件、Gamma均值尺度恢复、冻结Decoder输入梯度；未运行模型|
|C0结果图|C11 probe_metrics.csv role=validation group=F；C13 frozen validation metrics.csv；C27 route improvement metrics.csv|11实例同角色；联合1/11、1/11、2/11；没有使用C27重现基线CSV替代原C3|

所有属于L2静态读取核对；没有本轮训练、神经推理、物理推进或C0复验。几何评分的字段算术复核不升级为新抓取实验。分数差异按版本解释，不重写历史值。
''')
(D/'LITERATURE_VERIFICATION.md').write_text('''# 新增物体数据来源文献

原参考文献字节保留为前缀，仅追加3项：

- calli2015ycb：作者实验室与YCB官方数据页核对2015 IEEE Robotics and Automation Magazine，22(3):36–52，DOI 10.1109/MRA.2015.2448951。来源：https://ycb-benchmarks.s3.amazonaws.com/index.html 及 https://personalrobotics.cs.washington.edu/publications/calli2015ycb/ 。
- downs2022gso：Google官方研究介绍与arXiv 2204.11918核对8名作者、标题和2022年。采用已核实的arXiv online条目，未猜会议DOI。来源：https://research.google/blog/scanned-objects-by-google-research-a-dataset-of-3d-scanned-common-household-items/ 及 https://arxiv.org/abs/2204.11918 。
- morrison2020egad：项目官网与arXiv 2003.01314核对Douglas Morrison、Peter Corke、Jürgen Leitner及2020年。采用已核实的arXiv条目，避免猜卷页。来源：https://dougsm.github.io/egad/ 及 https://arxiv.org/abs/2003.01314 。

本轮读取官方介绍、摘要和书目信息，未声称系统复现原论文、完整通读原论文或取得其比较结果。本文使用本地目录中的具体模型，不把公开数据集总规模写成本项目物体数量。
''')
old=json.loads((R/'thesis_audit/2026-11-29/collection_architecture_revision/wordcount/THESIS_WORD_COUNT.json').read_text());rows=[]
for p in changed:
 if p.endswith('.tex'):
  a=next((q['total'] for q in old['actual_files'] if q['path']==p),None);b=next((q['total'] for q in wc['actual_files'] if q['path']==p),None);rows.append((p,a,b))
(D/'WORDCOUNT_REVIEW.md').write_text('# 实际TeXcount\n\n命令：`./scripts/count_thesis_words.sh --files --output-dir thesis_audit/2026-11-29/ch05_figures_objects_dataset/wordcount`。\n\n|文件|本轮前|本轮后|\n|---|---:|---:|\n'+''.join(f'|{p}|{a}|{b}|\n' for p,a,b in rows)+f"\n实际接入正文聚合计数{wc['actual_compilation_source_body']['total']}，修改前{old['actual_compilation_source_body']['total']}。标题和图表文字计入，公式不加权；规则未修改。逐文件计数与聚合解析分别保留，不手工调平。旧脚本规划匹配和旧PDF项不作为本轮目录/页数依据。\n")
# Reading draft of newly inserted sections and chapter-5 modified context, from source.
parts=[]
for name,st,en in [('ch03_grasp_demonstrations.tex','为使候选搜索覆盖不同接触形状','抓取输入包括物体标识'),('ch04_multimodal_data.tex','面向合作项目的多任务示教需求','下面以明确的数据范围')]:
 s=(R/'thesis/body'/name).read_text();v=s[s.index(st):s.index(en)]
 v=re.sub(r'\\begin\{figure\}.*?\\end\{figure\}',lambda m:'\n[图：'+re.search(r'\\caption\{([^}]+)\}',m[0])[1]+']\n',v,flags=re.S)
 v=re.sub(r'\\(?:ref|eqref)\{([^}]+)\}',lambda m:numbers.get(m[1],('UNKNOWN',''))[0],v);v=re.sub(r'\\cite\{([^}]+)\}',r'[文献键：\1]',v);parts.append('## '+name+'\n\n'+v)
(D/'READING_DRAFT.md').write_text('# 物体筛选与合作采集补充阅读稿\n\n从当前LaTeX直接转换，表格和行内数学保留原LaTeX，未另写不同版本。第五章主要更换图稿，方法公式与实验结论不变。\n\n'+'\n\n'.join(parts))
# Full PDF all-page static check and new-figure page render.
pdf=pymupdf.open(D/'thesis_objects_dataset_ch05.pdf');pages=[];dest=D/'page_review';dest.mkdir(exist_ok=True)
caption_terms=['当前百物体候选名单','百物体候选集的公开来源','五任务历史可计入时长','冻结GMM与独立探针','三次候选评分','内部结构','冻结Decoder梯度路径','逐实例AUC与联合判定']
for i,p in enumerate(pdf):
 txt=p.get_text();flat=re.sub(r'\s','',txt);outside=[]
 for b in p.get_text('dict')['blocks']:
  for l in b.get('lines',[]):
   for q in l['spans']:
    x0,y0,x1,y1=q['bbox']
    if x0<-1 or y0<-1 or x1>p.rect.width+1 or y1>p.rect.height+1:outside.append(q['text'])
 row={'pdf_page':i+1,'text_chars':len(txt.strip()),'outside':outside}
 if any(t in flat for t in caption_terms):row['new_figure_page']=True;p.get_pixmap(matrix=pymupdf.Matrix(1.15,1.15),alpha=False).save(dest/f'page_{i+1}.png')
 pages.append(row)
(D/'pdf_checks.json').write_text(json.dumps({'pages':len(pdf),'detail':pages},ensure_ascii=False,indent=2))
log=(D/'build/thesis.log').read_text(errors='replace');checks={'duplicate_labels':sorted({x for x in labels if labels.count(x)>1}),'unresolved_refs':sorted(set(refs)-set(labels)),'missing_bibkeys':sorted(set(cites)-keys),'serious_log_lines':[s for s in log.splitlines() if any(x in s for x in ['Overfull','undefined','Missing character','too large'])],'old_bib_retained':bib.startswith((before/'thesis/reference.bib').read_text()),'chapter_5_numbered_math_unchanged':{}}
pat=r'\\begin\{(equation\*?|align\*?)\}(.*?)\\end\{\1\}'
for p in changed:
 if '/ch05_sections/' in p:checks['chapter_5_numbered_math_unchanged'][p]=re.findall(pat,(R/p).read_text(),re.S)==re.findall(pat,(before/p).read_text(),re.S)
(D/'static_checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2))
(D/'REVIEW.md').write_text(f'''# 第五章图稿及物体/采集目标补充

## 完成范围

第五章原有5图全部替换：两张GMM图加入Train/字典与候选实际记录，双域VAE图展开时序和条件分支，Translator图画出冻结Decoder输入梯度及独立部署路径，C0图展示11实例逐项结果。不是将原有文字框换配色。第五章公式、阈值及原实验结果表保持；仅补充示例身份和新图的引导文字。

第三章3.1增加公开来源、几何指标、版本化筛选与当前100物体总览，另附来源/跨度/评分统计图；OBJECT_INDEX.csv提供全部编号到原模型的对应。原PPT图涉及旧名单，未直接当成当前物体集；用当前100个网格纯几何投影重画，未执行新抓取或物理积分。

第四章4.5增加1000小时合作采集目标和历史生产规模，五任务时长表/堆叠图分别列成功和合法失败。用户已明确目标尚未完成，不写“已为合作项目收集1000小时”。合作方未提供，不补造名称或验收身份。

## 必须保留的事实

当前75 GSO、20 YCB、5 EGAD。92条旧权重、8条修订权重分别能复核到保存评分；一条低于声明的0.5门槛，配置仍保留。类别配额是初始组织目标，替换后的实分布按名单统计，不能称原配额全部严格满足。几何先验不是物理成功率。生产规模采用2026-11-18汇总、11-24读盘核对的107773条/745.138569小时，非服务器实时查询，也非全量质量认证；装配仅1登记asset。

## 编译与保护

完整PDF {len(pdf)}页（本轮前108页）。新图所在PDF页：{[r['pdf_page'] for r in pages if r.get('new_figure_page')]}。静态问题见static_checks.json；全页文字边界异常页数{sum(bool(r['outside']) for r in pages)}。新图页已渲染并应作放大视觉检查，不把自动检查等同人工全文审核。若存在模板字体代换或Underfull，完整保留构建日志。

正文仅修改第三、四章新增内容及第五章五图相关段落；第二章此前架构修订保留，主文件、摘要、第六七章不变。附加3条已核对来源文献，其余文献元数据保留。无训练、神经推理、物理推进、C0运行、Test/Holdout数组访问、commit/push或冻结。
''')
inputs={}
for f in D.glob('*_sources.json'):
 inputs.update(json.loads(f.read_text()).get('files',{}))
integ={'baseline':base,'changed':changed,'unchanged':unchanged,'evidence_inputs':inputs,'evidence_hash_match':all((R/p).is_file() and sha(R/p)==v for p,v in inputs.items()),'current_source_hashes_match_wordcount':all(sha(R/p)==v for p,v in wc['source_hashes'].items()),'pdf_sha256':sha(D/'thesis_objects_dataset_ch05.pdf'),'user_confirmed_1000h_is_target_not_completed':True,'code_data_model_modified':False,'new_training_inference_simulation_C0_Test_access':False}
(D/'integrity.json').write_text(json.dumps(integ,ensure_ascii=False,indent=2))
# Portable latest active TeX+graphics, excluding old/raw experiment data.
files={R/p for p in active}|{R/'thesis/reference.bib'};files.update(p for p in (R/'thesis').iterdir() if p.suffix in ['.sty','.cls','.cfg','.bst'])
for s in texts.values():
 for path in re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',s):
  q=R/'thesis'/path
  if not q.is_file():raise ValueError(('missing graphic',q))
  files.add(q)
with zipfile.ZipFile(D/'thesis_objects_dataset_ch05_source.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in sorted(files):z.write(p,str(p.relative_to(R)))
 z.writestr('README.txt','当前完整活动TeX源、模板及图稿。进入thesis后用XeLaTeX/BibTeX编译；需已安装TeX包、Fandol与TeX Gyre字体。没有实验数据或神经模型。待人工审核，非冻结版本。')
print(json.dumps({'pages':len(pdf),'new_figure_pages':[r['pdf_page'] for r in pages if r.get('new_figure_page')],'wordcount':wc['actual_compilation_source_body']['total'],'checks':checks,'evidence_hashes_match':integ['evidence_hash_match']},ensure_ascii=False,indent=2))
