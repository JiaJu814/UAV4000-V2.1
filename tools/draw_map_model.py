"""Render the geometry directly from current configuration and map generator."""
import sys, json, hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import Circle, Rectangle
from matplotlib.lines import Line2D
from uav92.config import GRID_SIZE, STEP_M, N_TARGETS, RADII, environment_config
from uav92.maps import make_map
from uav92.geometry import hits

OUT=Path('reports/model_audit_20261213')
OUT.mkdir(exist_ok=True)
targets=make_map(1000)
physical=targets*STEP_M
extent=(GRID_SIZE-1)*STEP_M
assert (GRID_SIZE,STEP_M,N_TARGETS,tuple(RADII))==(9,50.0,20,(0,50,75,100)), 'Map configuration changed; revise figure labels before rendering'
example=(4,4)
counts=[len(hits(example,targets,np.ones(N_TARGETS),r)) for r in RADII]
grid=np.array([(x,y) for x in range(GRID_SIZE) for y in range(GRID_SIZE)])*STEP_M
data=dict(environment=environment_config(),seed=1000,target_grid=targets.tolist(),
          target_metres=physical.tolist(),example_grid=example,
          example_targets_in_radius=dict(zip(map(str,RADII),counts)),
          source_sha256={name:hashlib.sha256(Path('uav92',name).read_bytes()).hexdigest()
                         for name in ('config.py','maps.py','geometry.py','uav_env.py')})
(OUT/'map_model_data.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
with mpl.rc_context({'font.family':'Microsoft YaHei','axes.unicode_minus':False,
                     'pdf.fonttype':42,'svg.fonttype':'path'}):
    fig=Figure(figsize=(15,9.4),dpi=200,facecolor='#f7f9fc')
    FigureCanvasAgg(fig)
    dark='#17324d';blue='#006da8';orange='#a94d12';purple='#75428a'
    fig.text(.055,.952,'400 m × 400 m 地图与交互模型',fontsize=24,color=dark,weight='bold')
    fig.text(.055,.908,'直接读取当前代码  ·  示例地图种子1000  ·  无人机位置用于采集覆盖示例',fontsize=12,color='#465a6c')
    ax=fig.add_axes((.06,.20,.51,.65),facecolor='white')
    ax.add_patch(Rectangle((0,0),extent,extent,facecolor='none',edgecolor=dark,lw=1.5,zorder=2))
    ax.scatter(grid[:,0],grid[:,1],s=13,c='#b5c2cd',marker='.',zorder=3)
    ax.scatter(physical[:,0],physical[:,1],s=58,c=orange,marker='o',edgecolors='white',linewidths=.9,zorder=5)
    for i,(x,y) in enumerate(physical):
        ax.annotate(str(i),(x,y),xytext=(5,5),textcoords='offset points',fontsize=8.5,color=orange,zorder=7)
    styles=[(100,purple,'--'),(75,'#667333','-.'),(50,blue,':')]
    for radius,color,style in styles:
        ax.add_patch(Circle((200,200),radius,fill=False,edgecolor=color,lw=1.8,ls=style,zorder=4))
    ax.scatter([200],[200],marker='^',s=145,color=blue,edgecolors='white',zorder=9)
    ax.annotate('覆盖示例位置 (200, 200) m',(200,200),xytext=(115,140),fontsize=10,
                arrowprops=dict(arrowstyle='-',color=blue),color=blue,zorder=10)
    ax.scatter([0],[0],marker='*',s=260,color=dark,zorder=8)
    ax.annotate('基地 (0, 0)',(0,0),xytext=(12,15),textcoords='offset points',fontsize=10,color=dark)
    ax.set(xlim=(-62,430),ylim=(-62,430),aspect='equal',xlabel='X / m',ylabel='Y / m')
    ticks=np.arange(0,extent+1,50)
    ax.set_xticks(ticks);ax.set_yticks(ticks)
    ax.grid(color='#e3e8ef',lw=.7);ax.tick_params(labelsize=9,colors=dark)
    ax.annotate('',(0,-37),(extent,-37),arrowprops=dict(arrowstyle='<->',color=dark,lw=1.5))
    ax.text(extent/2,-33,'400 m = 8 段 × 50 m',ha='center',va='bottom',fontsize=12,color=dark)
    ax.annotate('',(-37,0),(-37,extent),arrowprops=dict(arrowstyle='<->',color=dark,lw=1.5))
    ax.text(-42,extent/2,'400 m',ha='right',va='center',rotation=90,fontsize=12,color=dark)
    for spine in ax.spines.values():spine.set_visible(False)
    legend=[Line2D([],[],marker='.',ls='',color='#8294a4',label='可达位置，共81个'),
            Line2D([],[],marker='o',ls='',color=orange,label='目标节点，共20个'),
            Line2D([],[],marker='*',ls='',color=dark,markersize=12,label='基地'),
            *[Line2D([],[],ls=style,color=color,label=f'R = {radius} m') for radius,color,style in reversed(styles)]]
    fig.legend(handles=legend,loc='lower left',bbox_to_anchor=(.065,.065),ncol=3,fontsize=10,
               frameon=False,columnspacing=1.5,labelspacing=.85)
    fig.text(.63,.855,'每边9个位置，共8个间隔',fontsize=16,color=dark,weight='bold')
    fig.text(.63,.818,'(i, j) ∈ {0,…,8}²，实际坐标为 (50i, 50j) m\n20个目标从80个非基地位置无放回抽取',fontsize=11.5,color=dark,linespacing=1.7,va='top')
    move=fig.add_axes((.68,.57,.20,.20));move.set(xlim=(-1.65,1.65),ylim=(-1.65,1.65),aspect='equal');move.axis('off')
    move.scatter([0],[0],s=70,c=blue)
    for x,y,label in [(1,0,'东 0'),(-1,0,'西 2'),(0,1,'北 3'),(0,-1,'南 1')]:
        move.annotate('',(x,y),(0,0),arrowprops=dict(arrowstyle='-|>',color=blue,lw=2))
        move.text(x*1.35,y*1.35,label,ha='center',va='center',fontsize=11,color=dark)
    fig.text(.63,.555,'一次动作移动50 m，速度20 m/s，耗时2.5 s',fontsize=11,color=dark)
    fig.text(.63,.493,'采集按水平欧氏距离判定',fontsize=15,color=dark,weight='bold')
    fig.text(.63,.454,'R = 0 / 50 / 75 / 100 m\n移动后自动采集半径内的所有未采节点\n示例位置覆盖的目标数分别为 '+ ' / '.join(map(str,counts)),fontsize=11.5,color=dark,linespacing=1.7,va='top')
    fig.text(.63,.335,'每个目标节点仅采集一次',fontsize=15,color=dark,weight='bold')
    fig.text(.63,.297,'单步耗能 = 移动能耗 + 本步新采节点数 × 单点采集能耗\n越界时位置不变，仍扣移动能耗\n全采20点并回基地，扣降落能耗后预算非负才成功',fontsize=11,color=dark,linespacing=1.8,va='top')
    fig.text(.63,.161,'固定作业高度50 m，仅用于起降能耗\n图中圆为水平采集覆盖范围',fontsize=11,color='#465a6c',linespacing=1.7,va='top')
    fig.text(.055,.027,'几何核对依据为 config.py / maps.py / geometry.py。400 m为可达坐标端点跨度，图中目标来自实际地图生成器。',fontsize=9.5,color='#465a6c')
    for suffix in ('png','pdf','svg'):
        fig.savefig(OUT/f'map_model_400m.{suffix}',dpi=200,facecolor=fig.get_facecolor())
    print('Saved',OUT/'map_model_400m.png',data['example_targets_in_radius'])
