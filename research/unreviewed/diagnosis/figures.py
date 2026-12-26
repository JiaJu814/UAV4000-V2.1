from pathlib import Path
import os,json,csv,sys
import numpy as np
out=Path(__file__).resolve().parent
os.chdir(out)
os.environ['MPLCONFIGDIR']=str(out/'.mpl')
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
mpl.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.unicode_minus':False,'text.color':'#173548','axes.labelcolor':'#34566b','axes.edgecolor':'#91a4ae','xtick.color':'#456273','ytick.color':'#456273'})
keys=['A40','B40','C40','B80','C80','B160']
ds={k:np.load(k+'.npz')['d'] for k in keys}
base=json.loads(Path('scan.json').read_bytes())
def hit(d,w=40):
 def roll(i):
  cum=np.pad(np.cumsum(d[:,:,i],axis=1),((0,0),(1,0)))
  return cum[:,w:]-cum[:,:-w]
 found=(roll(8)>=.8*w)&(roll(10)<160)&(roll(11)==0)&(roll(12)<1e-8)&(roll(9)==0)
 return np.where(found.any(1),found.argmax(1)+w,0)
def edge(pos):
 return np.minimum(pos,4000-pos).min(axis=-1)<=250
def writecsv():
 with open('evidence.csv','w',encoding='utf-8-sig',newline='') as f:
  wr=csv.writer(f)
  wr.writerow('model map_seed early120_NE_steps explore_steps collected walls tail120_outward_steps tail120_still_steps tail120_walls tail120_queries tail120_rx_s tail120_new_nodes tail120_new_cells tail120_reward alert20 alert40 alert60 edge400 probe_edge420 probe_edge600 probe_collected600'.split())
  for k,d in ds.items():
   r=np.load(k+'_return.npy')
   flags=np.stack([hit(d,w) for w in [20,40,60]],1)
   for i,m in enumerate(d):
    t=m[-120:]
    wr.writerow([k,23000+i,(m[:120,4:6]>0).all(1).sum(),(m[:,9]==0).sum(),m[-1,22],m[:,8].sum(),((t[:,:2]==4000)&(t[:,4:6]>0)).any(1).sum(),(np.linalg.norm(t[:,6:8]-t[:,:2],axis=1)<1e-6).sum(),*t[:,[8,14,12,11,10,15]].sum(0),*flags[i],*edge(r[i,[0,20,-1],:2]),r[i,-1,3]])
def draw():
 fig,axs=plt.subplots(2,3,figsize=(12,8.6))
 fig.subplots_adjust(top=.845,bottom=.105,left=.055,right=.97,hspace=.39,wspace=.2)
 fig.text(.056,.941,'无人机飞到哪里，最后又停在哪里？',fontsize=21,fontweight='bold')
 fig.text(.056,.894,'原始开发集验证  /  每幅叠加同一批 50 张地图，起点均为左下角的基地。横、纵坐标单位为千米。',fontsize=11)
 for i,(ax,k) in enumerate(zip(axs.flat,keys)):
  d=ds[k]
  paths=np.concatenate([d[:,:1,:2],d[:,:,6:8]],axis=1)/1000
  for pts in paths:ax.plot(*pts.T,c='#116a8b',lw=1,alpha=.22)
  ax.scatter(*paths[:,-1].T,s=22,c='#c94f12',marker='x',lw=1.1,zorder=4)
  ax.scatter([0],[0],s=30,c='#173548',marker='s',zorder=5)
  ax.set(xlim=(-.09,4.09),ylim=(-.09,4.09),xticks=range(5),yticks=range(5),aspect='equal')
  ax.set_axisbelow(True);ax.grid(color='#dfe7ec',lw=.7);ax.tick_params(labelsize=9,length=0,pad=5)
  ax.set_title(k[0]+'   /   '+str(int(k[1:])//10)+' 万步',loc='left',weight='bold',fontsize=12,pad=10)
  ax.set_title('终点靠边  %d/50'%edge(d[:,-1,6:8]).sum(),loc='right',fontsize=10,color='#96400b',pad=10)
 fig.text(.056,.038,'■  基地       蓝线  飞行轨迹       ×  终点       靠边指终点距最近边界 ≤ 250 m。重叠的线和终点可能看起来只有一条或一个。',fontsize=10)
 fig.savefig('routes.png',dpi=150);plt.close(fig)
if __name__=='__main__':writecsv();draw()

