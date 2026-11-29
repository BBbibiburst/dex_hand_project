from pathlib import Path
import sys,json,re,hashlib
R=Path('/home/zmy/dex_hand_project');D=Path(__file__).parent;sys.path.insert(0,str(R/'thesis/.tools/python'));import pymupdf
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();base=json.loads((D/'baseline.json').read_text());changed={p:{'before':v,'after':sha(R/p)} for p,v in base.items() if sha(R/p)!=v};src=json.loads((D/'sources.json').read_text());wc=json.loads((D/'wordcount/THESIS_WORD_COUNT.json').read_text());old=json.loads((R/'thesis_audit/2026-11-29/nut_assembly_object_revision/wordcount/THESIS_WORD_COUNT.json').read_text());file='thesis/body/ch03_grasp_demonstrations.tex';oldcount=next(q['total'] for q in old['actual_files'] if q['path']==file);count=next(q['total'] for q in wc['actual_files'] if q['path']==file)
s=(R/file).read_text();i=s.index('图\\ref{fig:ch03_overall_pipeline}展示');j=s.index('机器人约束筛选将对象相对目标',i);(D/'READING_DRAFT.md').write_text('# 抓取案例图配套阅读稿\n\n由当前LaTeX转换，保留引用标签。\n\n'+s[i:j])
(D/'EVIDENCE_MAP.md').write_text('# 保存数据与重建范围\n\n|物体|保持阶段所选帧|保存接触数|历史执行|重建接近末帧距保存目标/m|原记录接近误差/m|\n|---|---:|---:|---|---:|---:|\n'+''.join(f"|{q['object_id']}|{q['stored_frame']}|{q['saved_contact_count_at_frame']}|{q['historical_success']}|{q['archived_model_ee_to_saved_target_m']:.10f}|{q['historical_approach_position_error']:.10f}|\n" for q in src['records'])+'\n各输入文件Hash及归档关节地址在sources.json。各案例manifest与episode.npz取自dex_hand_top100_v2/grasp对应对象seed_0000，统一取stage=5最后一帧；绿色路径仅用stage=3保存qpos重建。归档MJB取自five_task_p44_integration_2026-11-05的Sugar源记录，用于四例机器人几何；物体网格分别取公开资产目录，中心化和缩放按现有目录合同。\n\n重建与历史末端误差的一致性是坐标/运动学核对，不是新IK或物理验证。几何显示采用二次误差网格简化（手部每mesh至多1200面、物体5000面），不以显示网格重新计算穿透、力闭合或碰撞。候选点为保存几何接触候选，不是重新测量的接触力。未使用参考截图来源不明的Efc或PASS。Apple为历史失败，三个成功案例不汇总为新的成功率。\n')
(D/'WORDCOUNT_REVIEW.md').write_text(f'# 实际TeXcount\n\n命令：`./scripts/count_thesis_words.sh --files --output-dir thesis_audit/2026-11-29/grasp_case_geometry_revision/wordcount`。\n\n第三章 {oldcount} → {count}（{count-oldcount:+}）；当前正文聚合计数{wc["actual_compilation_source_body"]["total"]}。计数规则未改。标题、图表文字计入，公式无加权。旧脚本的规划匹配和旧PDF项不代表本轮状态。\n')
active='\n'.join((R/p).read_text() for p in wc['actual_include_graph']['files']);labels=re.findall(r'\\label\{([^}]+)\}',active);refs=re.findall(r'\\(?:ref|eqref)\{([^}]+)\}',active);log=(D/'build/thesis.log').read_text(errors='replace');checks={'duplicate_labels':sorted({x for x in labels if labels.count(x)>1}),'missing_refs':sorted(set(refs)-set(labels)),'serious_log_lines':[l for l in log.splitlines() if any(x in l for x in ['Overfull','undefined','Missing character','too large'])]};(D/'static_checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2))
aux='\n'.join(p.read_text(errors='replace') for p in (D/'build').rglob('*.aux'));n=re.search(r'\\newlabel\{fig:ch03_overall_pipeline\}\{\{([^}]+)\}\{([^}]+)\}',aux);figlabel=n.groups() if n else 'UNKNOWN';pdf=pymupdf.open(D/'thesis_grasp_geometry_revision.pdf');out=D/'page_review';out.mkdir(exist_ok=True);pages=[]
for k,p in enumerate(pdf):
 if '四个保存抓取案例' in re.sub(r'\s','',p.get_text()):p.get_pixmap(matrix=pymupdf.Matrix(1.3,1.3),alpha=False).save(out/f'page_{k+1}.png');pages.append(k+1)
(D/'REVIEW.md').write_text(f'''# 抓取图重绘审核

按参考图的手部—物体—接触—接近路径组合方式重绘，用两列排版适应论文。选择有保存数组的Sugar Box、Tomato Soup Can、Mustard Bottle与Apple，保留失败案例；没有为凑参考图四个对象而制造不存在的数据。

原图fig:ch03_overall_pipeline已替换；当前编号及正文页码为{figlabel}。新图包含完整手部网格、各物体几何、保存候选接触点、接近阶段末端路径，下方是归一化形状与MuJoCo静态资产渲染；均非实机照片。仅运行mj_kinematics和静态资产渲染所需mj_forward，无物理积分、IK求解、抓取优化、神经推理或新Strict验证。EGL设备警告保存在draw.log，未声称使用硬件GPU，最终静态渲染成功。

同一归档机器人模型复用到四条26维保存记录，地址名称已列示，所算接近末端误差与历史元数据相符。该核对不认证四条原始模型的全部动力学参数。图中接触点不称实际力闭合，路径不称无碰撞；SUCCESS/FAILED只表达各自历史执行结果，未混入Strict等级。

完整PDF {len(pdf)}页；相关PDF页{pages}。静态检查{json.dumps(checks,ensure_ascii=False)}。仅第三章对应图、图注及引导段落修改，其他章节、主文件和参考文献对本轮基线不变。修改前源在before；模型/数据只读。未commit/push或冻结。\n''')
obj={'changed':changed,'unchanged':{p:v for p,v in base.items() if p not in changed},'source_inputs_match':all(sha(R/p)==v for p,v in src['inputs'].items()),'wordcount_sources_match':all(sha(R/p)==v for p,v in wc['source_hashes'].items()),'pdf_sha256':sha(D/'thesis_grasp_geometry_revision.pdf'),'no_physics_steps_IK_training_neural_inference':True};(D/'integrity.json').write_text(json.dumps(obj,ensure_ascii=False,indent=2))
print(json.dumps({'pages':len(pdf),'figure_page':pages,'chapter3_count':count,'checks':checks,'sources_match':obj['source_inputs_match']},ensure_ascii=False))
