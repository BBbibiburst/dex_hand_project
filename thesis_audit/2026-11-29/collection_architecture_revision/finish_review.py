from pathlib import Path
import json,re,sys,hashlib,csv
R=Path('/home/zmy/dex_hand_project');D=Path(__file__).parent;sys.path.insert(0,str(R/'thesis/.tools/python'));import pymupdf
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
sources={'模型配置解析与装配':'source/robots/builder.py','环境复位、动作与任务评价':'source/envs/rl_env.py','控制组合':'source/control/composite.py','触觉接口':'source/sensors/base.py','采集协调、子进程与续租':'source/data/production_coordinator.py','队列、事务、登记与去重':'source/data/production_queue.py','动作前后记录与缓存':'source/data/production_recorder.py','内层有限监督':'source/data/production_supervisor.py','外层退避与故障分类':'apps/collection_autorecover.py','服务生命周期':'scripts/install_collection_autorecover_service.sh','看板':'apps/watch_collection.py'}
(D/'EVIDENCE_MAP.md').write_text('# 图文证据对应\n\n本轮为L2静态代码核对，不产生运行或性能验证。用户image.png仅作分层表达参考，未用其文字推定实际功能。\n\n|论点|代码|核对位置|\n|---|---|---|\n'+''.join(f'|{a}|{p}|'+('；'.join(f'{i}: {s.strip()[:85]}' for i,s in enumerate((R/p).read_text().splitlines(),1) if s.lstrip().startswith(('def ','class ')))[:900])+'|\n' for a,p in sources.items())+'\n五任务历史样本、数据规模和Strict结果维持原版本。本图不宣称所有输入接口、算法训练和实机部署均完成验证；近期监督实现单独介绍。\n')
wc=json.loads((D/'wordcount/THESIS_WORD_COUNT.json').read_text());old=json.loads((R/'thesis_audit/2026-11-28/annotation_R2_complete/wordcount/THESIS_WORD_COUNT.json').read_text())
changes=[]
for name in ['ch02_simulation_platform.tex','ch04_multimodal_data.tex']:
 p='thesis/body/'+name;now=next(q['total'] for q in wc['actual_files'] if q['path']==p);before=next(q['total'] for q in old['actual_files'] if q['path']==p);changes.append((p,before,now,now-before))
(D/'WORDCOUNT_REVIEW.md').write_text('# 实际TeXcount\n\n命令：`./scripts/count_thesis_words.sh --files --output-dir thesis_audit/2026-11-29/collection_architecture_revision/wordcount`。\n\n|文件|修改前|修改后|差值|\n|---|---:|---:|---:|\n'+''.join(f'|{p}|{a}|{b}|{c:+}|\n' for p,a,b,c in changes)+f"\n实际接入正文总计：{wc['actual_compilation_source_body']['total']}（原{old['actual_compilation_source_body']['total']}）。计数规则未改，图表标题及表格文字计入，公式不按字数加权。章节篇幅已增加，非沿用此前章节预算合格结论。原脚本规划匹配及旧PDF项有历史限制，当前PDF页数以本轮实际文件读取为准。\n")
aux='\n'.join(p.read_text(errors='replace') for p in (D/'build').rglob('*.aux'));nums={a:(b,c) for a,b,c in re.findall(r'\\newlabel\{([^}]+)\}\{\{([^}]+)\}\{([^}]+)\}',aux)}
# Reading copy is derived from exact updated section sources.
parts=[]
for fn,sections in [('ch02_simulation_platform.tex',['系统需求与总体架构']),('ch04_multimodal_data.tex',['示教数据采集与关联机制','轨迹质量审计与数据清洗'])]:
 s=(R/'thesis/body'/fn).read_text()
 for title in sections:
  i=s.index('\\section{'+title+'}');j=s.find('\\section{',i+1);part=s[i:j if j>=0 else len(s)]
  part=re.sub(r'\\begin\{figure\}.*?\\end\{figure\}',lambda m:'\n[图：'+re.search(r'\\caption\{([^}]+)\}',m[0])[1]+']\n',part,flags=re.S)
  part=re.sub(r'\\section\{([^}]+)\}',r'## \1\n',part);part=re.sub(r'\\label\{[^}]+\}','',part)
  part=re.sub(r'\\(?:ref|eqref)\{([^}]+)\}',lambda m:nums.get(m[1],('UNKNOWN',''))[0],part)
  part=re.sub(r'\\(?:mbox|texttt|textbf|emph)\{([^}]+)\}',r'\1',part).replace('\\_','_').replace('\\%','%').replace('~',' ')
  parts.append(part)
(D/'READING_DRAFT.md').write_text('# 采集平台架构补充阅读稿\n\n从修改后的LaTeX直接转换。保留原公式与表格LaTeX，避免另写不同版本。范围：第二章2.1、第四章4.2及4.4。\n\n'+'\n\n'.join(parts))
pdf=pymupdf.open(D/'thesis_collection_architecture.pdf');pages=[];O=D/'page_review';O.mkdir(exist_ok=True)
for i,p in enumerate(pdf):
 text=p.get_text();outside=[]
 for b in p.get_text('dict')['blocks']:
  for l in b.get('lines',[]):
   for s in l['spans']:
    x0,y0,x1,y1=s['bbox']
    if x0<-1 or y0<-1 or x1>p.rect.width+1 or y1>p.rect.height+1:outside.append(s['text'])
 row={'pdf_page':i+1,'text_chars':len(text.strip()),'outside':outside};pages.append(row)
 if '配置装配、运行组件' in text or '调度、执行、登记与监督' in text:
  p.get_pixmap(matrix=pymupdf.Matrix(1.3,1.3),alpha=False).save(O/f'page_{i+1}.png');row['new_figure_page']=True
(D/'pdf_checks.json').write_text(json.dumps({'pages':len(pdf),'detail':pages},ensure_ascii=False,indent=2))
joined='\n'.join((R/p).read_text() for p in wc['actual_include_graph']['files']);labels=re.findall(r'\\label\{([^}]+)\}',joined);refs=re.findall(r'\\(?:ref|eqref)\{([^}]+)\}',joined)
log=(D/'build/thesis.log').read_text(errors='replace');checks={'duplicate_labels':sorted({x for x in labels if labels.count(x)>1}),'unresolved_refs':sorted(set(refs)-set(labels)),'serious_log_lines':[x for x in log.splitlines() if any(v in x for v in ['Overfull','undefined','Missing character','too large'])]}
(D/'static_checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2))
protected=json.loads((D/'protected_before.json').read_text());verified={p:{'before':v,'after':sha(R/p),'unchanged':v==sha(R/p)} for p,v in protected.items()}
(D/'integrity.json').write_text(json.dumps({'protected_files':verified,'code_sources':{p:sha(R/p) for p in sources.values()},'illustrative_input':{'path':'image.png','sha256':sha(R/'image.png')},'changed_body_files':{p:sha(R/p) for p,_,_,_ in changes},'new_figures':{str(p.relative_to(R)):sha(p) for p in (R/'thesis/figures/collection_architecture_20261129').glob('*')},'new_pdf_sha256':sha(D/'thesis_collection_architecture.pdf'),'no_training_inference_simulation':True,'no_commit_push_freeze':True},ensure_ascii=False,indent=2))
(D/'REVIEW.md').write_text(f'''# 采集平台架构图文修订

## 完成内容

第二章2.1替换图2-1，区分资产、装配、运行、环境和应用调用；增加描述符、安装组合、任务场景扩展、复位和单步协作说明。原模型实景渲染及其他图继续保留。本次架构图以PDF和SVG保存，均为原生矢量图，不使用生成式图片表达代码结构。

第四章4.2新增生产采集总图，覆盖配置、队列、协调器、独立Worker、记录、验证去重与登记；4.4展开租约、状态转换及分层监督。租约续期由协调器管理，服务管理器启动监督进程，图中不误画为服务直接绕过监督启动协调器。记录模块属于Worker内部执行的功能，图中按职责展开，不表示单独的记录服务进程。

## 版本和结论

按当前实现解释近期外置盘生产采集的监督机制；历史样本规模、版本合同和验证结论不变。并发配置与有效执行数分开，重启有故障分类和预算，保护性停止不画成任意重启。没有新增吞吐、成功率、无损恢复保证或训练效果结论。

## 编译与静态核对

完整预览{len(pdf)}页，原106页。新图：图{nums.get('fig:ch02_architecture')}与图{nums.get('fig:ch04_collection_architecture')}，元组第二项为印刷页码。新图所在PDF页{[q['pdf_page'] for q in pages if q.get('new_figure_page')]}，已输出供放大检查。第四章后续图号由LaTeX自动顺延，交叉引用按标签解析。

静态检查：{json.dumps(checks,ensure_ascii=False)}。全页文字边界异常页数：{sum(bool(q['outside']) for q in pages)}。这不是全篇逐字人工校对；最终以用户阅读审核为准。当前工具链字体代换、glossaries提示如有仍保留在完整日志中，未修改全局模板。

## 交付及保护

正文仅改第二章与第四章；主文件、文献、第五至七章子节及模板的Hash核对见integrity.json。修改前正文在before，差异在changes.diff；阅读稿由当前LaTeX转换，数字见WORDCOUNT_REVIEW。未修改生产代码或数据，未启动训练、推理、仿真、服务器任务，未commit/push或冻结。
''')
print(json.dumps({'pages':len(pdf),'figure_pages':[r['pdf_page'] for r in pages if r.get('new_figure_page')],'checks':checks,'protected_all_unchanged':all(x['unchanged'] for x in verified.values()),'body_total':wc['actual_compilation_source_body']['total']},ensure_ascii=False,indent=2))
