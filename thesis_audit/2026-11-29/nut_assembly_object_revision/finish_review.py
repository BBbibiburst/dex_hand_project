from pathlib import Path
import json,re,hashlib,sys
R=Path('/home/zmy/dex_hand_project');D=Path(__file__).parent;sys.path.insert(0,str(R/'thesis/.tools/python'));import pymupdf
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();base=json.loads((D/'baseline.json').read_text());changed={p:{'before':v,'after':sha(R/p)} for p,v in base.items() if sha(R/p)!=v};wc=json.loads((D/'wordcount/THESIS_WORD_COUNT.json').read_text());old=json.loads((R/'thesis_audit/2026-11-29/ch05_figures_objects_dataset/wordcount/THESIS_WORD_COUNT.json').read_text());path='thesis/body/ch03_grasp_demonstrations.tex';a=next(v['total'] for v in old['actual_files'] if v['path']==path);b=next(v['total'] for v in wc['actual_files'] if v['path']==path)
(D/'WORDCOUNT_REVIEW.md').write_text(f'# 实际TeXcount\n\n命令：`./scripts/count_thesis_words.sh --files --output-dir thesis_audit/2026-11-29/nut_assembly_object_revision/wordcount`。\n\n第三章：{a} → {b}，差值{b-a:+}。全篇实际接入正文聚合计数{wc["actual_compilation_source_body"]["total"]}。规则未修改，图表标题和正文计入，公式不加权。旧脚本的规划和过期PDF字段不作为当前目录或页数依据。\n')
s=(R/path).read_text();i=s.index('装配任务另使用程序化配合件');j=s.index('NutAssembly包含抓持Bolt',i);part=s[i:j];part=re.sub(r'\\begin\{figure\}.*?\\end\{figure\}',lambda m:'\n[图：'+re.search(r'\\caption\{([^}]+)\}',m[0])[1]+']\n',part,flags=re.S);(D/'READING_DRAFT.md').write_text('# NutAssembly物体补充阅读稿\n\n以下直接由当前LaTeX转换，行内数学和引用标签保留。\n\n'+part)
aux='\n'.join(p.read_text(errors='replace') for p in (D/'build').rglob('*.aux'));nums={k:(n,pg) for k,n,pg in re.findall(r'\\newlabel\{([^}]+)\}\{\{([^}]+)\}\{([^}]+)\}',aux)}
active='\n'.join((R/p).read_text() for p in wc['actual_include_graph']['files']);labels=re.findall(r'\\label\{([^}]+)\}',active);refs=re.findall(r'\\(?:ref|eqref)\{([^}]+)\}',active);log=(D/'build/thesis.log').read_text(errors='replace');checks={'duplicate_labels':sorted({x for x in labels if labels.count(x)>1}),'missing_refs':sorted(set(refs)-set(labels)),'serious_log_lines':[l for l in log.splitlines() if any(x in l for x in ['Overfull','undefined','Missing character','too large'])]};(D/'static_checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2))
pdf=pymupdf.open(D/'thesis_nut_assembly_revision.pdf');dest=D/'page_review';dest.mkdir(exist_ok=True);pages=[]
for n,p in enumerate(pdf):
 txt=re.sub(r'\s','',p.get_text())
 if any(x in txt for x in ['程序化装配件的截面配合参数','NutAssembly历史100个程序化变体']):
  p.get_pixmap(matrix=pymupdf.Matrix(1.2,1.2),alpha=False).save(dest/f'page_{n+1}.png');pages.append(n+1)
source=json.loads((D/'sources.json').read_text());(D/'REVIEW.md').write_text(f'''# NutAssembly物体介绍补充与核对

## 新增内容

第三章多任务专家示教节、原NutAssembly段落之前，增加三段说明及两幅矢量图：图{nums.get('fig:ch03_nut_mating_roles')}为截面参数与任务关系；图{nums.get('fig:ch03_nut_historical_variants')}为历史100变体总览（元组第二项为正文页码）。解释10截面×10尺寸族、固定孔座、自由插销、把手与肩部、截面朝向周期及配合间隙。

## 依据与边界

读取outputs/nut_assembly_top100_final/variant_000至099/best_trajectory/manifest.json中的metadata.variant，完整参数在NUT_VARIANT_PARAMETERS.csv；100个索引一一核对，未启动环境或新回放。读取源码了解任务与几何接口，不调用当前生成函数去替代历史参数。图片灰色外壁为概念截面带，不是物理壁厚测量；侧视图为结构关系示意，非等比例实机照片或实验截图。

历史孔内切直径68–76 mm、标称间隙14/15 mm。圆形用半径差，正n边形用孔内切半径减插销外接半径乘cos(pi/n)计算法向间隙。7条三角截面受40 mm轴半径上限影响，实际间隙超过标称，全部范围14–18 mm；没有把标称字段强行改成计算值。当前函数的孔径与间隙不同，版本区别在正文集中解释。圆形在现行碰撞模型中以24段离散几何近似，截面总览用理想圆形表示。

100个程序化编号与公开数据集百物体、登记asset数和独立Root分开；原100 SUCCESS为历史结果，未改成当前100物体独立验收，也不扩展第四章装配单登记asset的生产覆盖。没有更改已有成功记录、Strict门槛或统计结果。

## 编译与保护

全文PDF {len(pdf)}页。新图相关PDF页{pages}，已渲染待放大视觉核对。静态结果：{json.dumps(checks,ensure_ascii=False)}。仅第三章正文有改动，主文件、参考文献与其余章节对本轮基线Hash不变；未改生产代码/数据/模型，未训练、神经推理、物理积分或运行服务器任务，未commit/push和冻结。
''')
(D/'integrity.json').write_text(json.dumps({'changed':changed,'unchanged':{p:v for p,v in base.items() if p not in changed},'historical_inputs_match':all(sha(R/p)==v for p,v in source['historical_manifests'].items()),'code_sources_match':all(sha(R/p)==v for p,v in source['code'].items()),'pdf_sha256':sha(D/'thesis_nut_assembly_revision.pdf'),'figures':{str(p.relative_to(R)):sha(p) for p in (R/'thesis/figures/nut_assembly_20261129').glob('*')},'no_new_experiment':True},ensure_ascii=False,indent=2))
print(json.dumps({'pages':len(pdf),'figure_pages':pages,'changed':list(changed),'chapter3_wordcount':b,'checks':checks},ensure_ascii=False))
