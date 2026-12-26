"""Read both committed jobs. Report paired outcomes, including failed maps."""
import json
from statistics import mean
from zipfile import ZipFile, ZIP_DEFLATED
from v22_fog.e06_review import write_table
from v22_fog.replay_checkpoint import read_file
from .pair import CODES,BASE,DOC,review,plan


def analyze():
    summaries=[]; proofs=[]; maps=[]; archives=[]; hashes=[]
    for code in CODES:
        root=BASE/code
        attempt=2 if code=="E04b" else 1
        review(code,attempt)
        for i in range(1,attempt+1):
            proofs.append(dict(code=code,**json.loads((root/f'live-{i}.json').read_bytes())))
        key,job=next(iter(plan(code)[0].items()))
        folder=root/'checkpoints'/key
        status=json.loads((root/'logs/status.json').read_bytes())
        with sorted(folder.glob("attempt-*.jsonl"))[0].open(encoding="utf8") as f:
            hashes.append(json.loads(next(f))['network_hashes'])
        rec=read_file(folder/'resume.pt',job.identity())['validation'][-1]
        rows=rec['rows']
        choices=[(p,b) for r in rows for _,p,b in r['query_events']]
        m=rec['metrics']
        summaries.append(dict(code=code,seed=42,step=rec['steps'],n=len(rows),wins=m['wins'],
                         full=m['full_count'],collection=m['collection'],discovery=m['discovery'],
                         coverage=m['coverage'],service=m['service'],opportunities=len(choices),
                         skipped=sum(1-b for _,b in choices),mean_p=mean(p for p,_ in choices),
                         min_p=min(p for p,_ in choices),max_p=max(p for p,_ in choices),
                         ask_s=m['query_busy_s'],overlap_s=m['query_overlap_eligible_s'],
                         lost_rx_s=m['rx_loss_same_path_s'],energy=m['total_energy_j'],
                         last_session_s=status['session_s'],actor_sha256=rec['actor_sha256']))
        dest=DOC/code
        dest.mkdir(exist_ok=True)
        report=sorted(root.glob('reports/*/report.html'))[-1]
        for filename in ('report.html','Y_raw.csv','curves.csv','seed.csv'):
            (dest/filename).write_bytes((report.parent/filename).read_bytes())
        for path in root.glob('reports/*/*.zip'):
            with ZipFile(path) as z:
                assert not z.testzip()
            archives.append(path)
        if code!="E04b":
            maps.append(rows)
    assert hashes[0]==hashes[1]==hashes[2]
    pairs=[];routes=[]
    for x,y in zip(*maps,strict=True):
        assert x['map_seed']==y['map_seed'] and x['map_hashes']==y['map_hashes']
        row=dict(map_seed=x['map_seed'],**x['map_hashes'])
        for k in ('success','full','found_nodes','collected_nodes','opportunities','skipped','query_busy_s',
                  'first_find20_s','query_overlap_eligible_s','rx_loss_same_path_s','rx_s','total_energy_j','coverage'):
            for label,r in [('always',x),('learned',y)]:
                row[label+'_'+k]=r[k] if r[k]!=None else 'NA'
            row['delta_'+k]=y[k]-x[k] if None not in (x[k],y[k]) else 'NA'
        pairs.append(row)
        routes.append([[[round(a,1),round(b,1)] for a,b in r['path_m']] for r in (x,y)])
    write_table(DOC/'paired.csv',pairs)
    write_table(DOC/'summary.csv',summaries)
    write_table(DOC/'monitor.csv',proofs)
    (DOC/'initial.json').write_text(json.dumps(hashes,indent=2),encoding='utf8')
    print(summaries)
    print({k: [sum((r[k]>0)==True for r in pairs),sum(r[k]==0 for r in pairs),sum(r[k]<0 for r in pairs)] for k in ('delta_success','delta_collected_nodes')})
    page=(DOC/'template.html').read_text(encoding='utf8').replace('PAYLOAD',json.dumps([pairs,routes],separators=(',',':')))
    (DOC/'comparison.html').write_text(page,encoding='utf8')
    with ZipFile(BASE/'E05.zip','w',ZIP_DEFLATED) as z:
        for p in archives+list(DOC.iterdir()):
            if p.is_file() and p.name!='template.html':
                z.write(p,p.name)
    with ZipFile(BASE/'E05.zip') as z:
        assert not z.testzip()


if __name__=="__main__":
    analyze()
