from pathlib import Path
import os,subprocess,json
root=Path('/home/zmy/dex_hand_project');r=root/'thesis';d=root/'thesis_audit/2026-11-29/grasp_case_geometry_revision/layout_r1';out=d/'build';out.mkdir(exist_ok=True)
for n in ['body','back','front']:(out/n).mkdir(exist_ok=True)
env={**os.environ,'PATH':str(r/'.tools/.TinyTeX/bin/x86_64-linux')+':'+os.environ['PATH'],'BIBINPUTS':str(r)+':','BSTINPUTS':str(r)+':'}
with (d/'build.log').open('w') as f:
 for i in range(2):
  f.write('\nXELATEX PASS '+str(i+1)+'\n');f.flush();ret=subprocess.run(['xelatex','-file-line-error','--shell-escape','-synctex=1','-interaction=nonstopmode','-halt-on-error','-output-directory='+str(out),'thesis.tex'],cwd=r,env=env,stdout=f,stderr=subprocess.STDOUT)
  if ret.returncode:raise RuntimeError('xelatex failed '+str(ret.returncode))
  if False:
   ret=subprocess.run(['bibtex','thesis'],cwd=out,env=env,stdout=f,stderr=subprocess.STDOUT)
   if ret.returncode:raise RuntimeError('bibtex failed '+str(ret.returncode))
import shutil
shutil.copy2(out/'thesis.pdf',d/'thesis_grasp_compact.pdf')
print('BUILD COMPLETE',str(d/'thesis_grasp_compact.pdf'))
