"""Generate an offline viewer and static plots from finished E11 evidence."""
import gzip
import json
from pathlib import Path
import os
import tempfile
from .e11_history import read, embedded, E04, E06
from .e11 import OUT
from .e11_identity import archived


def plot():
    with tempfile.TemporaryDirectory() as cache:
        os.environ['MPLCONFIGDIR'] = cache
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt
        from matplotlib.font_manager import FontProperties
        font = Path('/System/Library/Fonts/Hiragino Sans GB.ttc')
        fp = FontProperties(fname=font) if font.exists() else FontProperties()
        rows = read(OUT/'summary_c.csv')
        fig,ax = plt.subplots(figsize=(9,4.3),layout='constrained')
        for j, (arm,color) in enumerate(zip(['P0','Fixed','Frontier'],['#15505d','#bb531e','#238578'])):
            y = [next(int(r['wins']) for r in rows if r['arm']==arm and r['scene']==s)
                 for s in ('dev','cluster','wide','split')]
            bars = ax.bar([i+(j-1)*.235 for i in range(4)], y, .205, color=color, label=arm)
            ax.bar_label(bars,padding=2)
        ax.set_xticks(range(4),['均匀 600/600','聚簇 600/600','均匀 800/800','另案 600/300'],fontproperties=fp)
        ax.set_ylim(0,60)
        ax.set_title('V2.2-E11    全采安全返航图数  /  每组 50 图',loc='left',fontproperties=fp,fontsize=15)
        ax.legend(frameon=False,ncols=3,loc='upper right',bbox_to_anchor=(1,1.12))
        ax.spines[['top','right']].set_visible(False)
        for ext in ['png','svg']:
            fig.savefig(OUT/('success.'+ext),dpi=240)
        plt.close(fig)


def generate():
    plot()
    data,table = {},[]
    for name in ['summary_a','summary_b','summary_c']:
        for r in read(OUT/(name+'.csv')):
            if name=='summary_a' and r['source']!='archive':
                continue
            if name=='summary_c' and r['scene'] in ('dev','cluster'):
                continue
            table.append([r['scene'],r['arm'],r['wins'],round(float(r['F'])*50),
                          round(float(r['D20'])*50),round(float(r['coverage'])*100,2),
                          round(float(r['elapsed_s']),2),round(float(r['total_energy_j'])/1000,2),
                          round(float(r['collection'])*100,1),round(float(r['service_fraction'])*100,1),
                          round(float(r['nodes_MJ']),2),
                          round(float(r['approach_mps']),2) if r['approach_mps'] else 'NA'])
    def add(t,r):
        entry = data.setdefault(t['scene'],{}).setdefault(t['arm'],{})
        entry[str(t['seed'])] = [int(r['W']),r['reason'],int(r['found_nodes']),int(r['collected_nodes']),
                                 [[round(x,1),round(y,1)] for x,y in t['path']],t['xy'],
                                 [[e[0],e[1],e[2]] for e in t.get('events',[])],
                                 float(r['elapsed_s']),float(r['total_energy_j'])]
    rows = {(r['scene'],r['arm'],r['seed']):r for r in read(OUT/'episodes.csv')}
    with gzip.open(OUT/'tracks.jsonl.gz','rt') as f:
        for line in f:
            t = json.loads(line)
            add(t,rows[t['scene'],t['arm'],str(t['seed'])])
    b = {r['map_seed']:r['path_m'] for r in embedded(E04/'report.html','const data=')['raw']
         if r['steps']==160000}
    d = embedded(E06/'routes.html','const all=')
    for r in read(OUT/'part_a_archive.csv'):
        seed,arm = int(r['seed']),r['arm']
        p = b[seed] if arm=='B160k' else d['DE0'+arm[4:-1]+'000']['maps'][str(seed)][0]
        add(dict(scene='history',seed=seed,arm=arm,path=p,xy=archived(seed)[0].tolist()),r)
    template = (OUT/'viewer.html.in').read_text()
    (OUT/'report.html').write_text(template.replace('__TABLE__',json.dumps(table))
        .replace('__DATA__',json.dumps(data,allow_nan=False,separators=(',',':'))))


if __name__=='__main__':
    generate()
