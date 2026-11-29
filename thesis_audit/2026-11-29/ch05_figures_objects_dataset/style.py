from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,Ellipse
import json,hashlib
R=Path('/home/zmy/dex_hand_project');D=Path(__file__).parent;O=R/'thesis/figures/ch05_revision_20261129';O.mkdir(exist_ok=True)
FONT=FontProperties(fname=str(R/'thesis/.tools/.TinyTeX/texmf-dist/fonts/opentype/public/fandol/FandolSong-Regular.otf'))
plt.rcParams.update({'font.size':11,'pdf.fonttype':3,'svg.fonttype':'path','mathtext.fontset':'stix','axes.spines.top':False,'axes.spines.right':False})
B='#245e85';G='#25877d';A='#bd682f';GREY='#617785'
def text(ax,x,y,s,size=11,color='#223b4b',ha='center',**kw):return ax.text(x,y,s,fontproperties=FONT,fontsize=size,color=color,ha=ha,va='center',linespacing=1.4,**kw)
def title(ax,s,size=12):ax.set_title(s,fontproperties=FONT,fontsize=size,loc='left',pad=8)
def box(ax,x,y,w,h,head,body='',color=B):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.15,rounding_size=.6',edgecolor=color,facecolor='#f2f7fa',lw=1));text(ax,x+w/2,y+h*.73,head,11,color)
 if body:text(ax,x+w/2,y+h*.33,body,10)
def arrow(ax,a,b,color=B,dash=False):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=12,color=color,lw=1.2,linestyle='--' if dash else '-'))
def save(f,n):
 f.savefig(O/(n+'.pdf'),bbox_inches='tight');f.savefig(O/(n+'.svg'),bbox_inches='tight');f.savefig(O/(n+'.png'),dpi=150,bbox_inches='tight');plt.close(f)
def prov(name,paths,extra):
 (D/(name+'_sources.json')).write_text(json.dumps({'files':{str(Path(p).relative_to(R)):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths},**extra},ensure_ascii=False,indent=2))
