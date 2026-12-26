"""Build a lightweight offline review from immutable local outputs."""
import csv,json,hashlib
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
from .e06 import ARMS,BASE,DOC
from .e06_review import assess,write_table


def build():
    out=DOC/'pilot42'
    states,summaries,_=assess(out)
    charts={};manifest=[];diag=[]; archives=[]
    for arm in ARMS:
        root=BASE/(arm+'_pilot')
        assert states[arm]['state'] in ('paused','finished')
        archives.append(next(root.glob('reports/*/*.zip')))
        for file in sorted(root.rglob('*')):
            if file.is_file():
                h=hashlib.sha256()
                with file.open('rb') as f:
                    for chunk in iter(lambda:f.read(1048576),b''):
                        h.update(chunk)
                manifest.append(dict(path=file.relative_to(BASE).as_posix(),size=file.stat().st_size,sha256=h.hexdigest()))
        for rec in json.loads((root/'logs'/(arm+'-42')/'dev.json').read_bytes()):
            step=rec['steps']
            stats=next(r for r in summaries if r['arm']==arm and r['step']==step)
            with (out/(stats['assistance']+'_maps.csv')).open(encoding='utf-8-sig') as f:
                rows={int(r['map_seed']):r for r in csv.DictReader(f) if r['arm']==arm and int(r['step'])==step}
            maps={}; signals=[]; corners=0; tail=0; outside=0; benefit=0
            for r in rec['rows']:
                i=r['map_seed']
                assert r['map_hashes']['combined']==rows[i]['combined']
                p=np.asarray(r['path_m'])
                maps[i]=[p.round(1).tolist(),r['collected_nodes'],int(rows[i]['H']),r['walls']]
                signals.extend([d[-8:] for d in r['decisions'] if d[3]=='explore'])
                corners+=int((p[-120:]==4000).all())
                tail+=int(np.all(np.minimum(p[-120:],4000-p[-120:]).min(1)<=250))
                outside+=int(int(rows[i]['H']) and rows[i]['exit_step']!='NA')
                benefit+=int(rows[i]['new60']!='NA' and float(rows[i]['new60'])>0)
            spread=np.ptp(signals,axis=1)
            diag.append(dict(arm=arm,step=step,tail_all_NE=corners,tail_all_near=tail,
                H_exit=outside,exit_then_found=benefit,explore_n=len(spread),
                range_median=np.median(spread),range_p95=np.percentile(spread,95),
                equal_rate=np.mean(spread<1e-7)))
            charts[arm+str(step)]=dict(maps=maps,stats=stats)
    write_table(out/'directions.csv',diag)
    write_table(out/'manifest.csv',manifest)
    template=Path(__file__).with_name('e06_routes.html').read_text(encoding='utf8')
    page=template.replace('PAYLOAD',json.dumps(charts,separators=(',',':')))
    (out/'routes.html').write_text(page,encoding='utf8')
    monitor=[json.loads(line) for line in (BASE/'monitor_check.jsonl').read_text(encoding='utf-8-sig').splitlines()]
    evidence=[r for r in monitor if r['experiment'].endswith('_pilot')]
    assert {r['arm'] for r in evidence if r['matches'] and not r['stale']}=={a+'-42' for a in ARMS}
    (out/'monitor.json').write_text(json.dumps(evidence,indent=2),encoding='utf8')
    with ZipFile(BASE/'E06_pilot42.zip','w',ZIP_DEFLATED) as z:
        for path in archives+list(out.glob('*'))+list(DOC.glob('*.md'))+[DOC/'config.yaml']:
            if path.is_file():
                z.write(path,path.name)
    with ZipFile(BASE/'E06_pilot42.zip') as z:
        assert not z.testzip()
    print(diag)


if __name__=='__main__':
    build()
