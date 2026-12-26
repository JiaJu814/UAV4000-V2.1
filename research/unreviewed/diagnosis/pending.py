from replay import *
from collections import Counter
torch.set_num_threads(1)
torch.set_grad_enabled(False)
for p in sorted((ROOT/'outputs/V22').glob('E0[345]/checkpoints/*/resume.pt')):
 ident=json.loads((p.parent/'identity.json').read_bytes())
 cfg=FogConfig.from_json(ident['config'])
 s=read_file(p,ident)
 logs=p.parents[2]/'logs'/p.parent.name
 alerts=[json.loads(x) for x in (logs/'alerts.jsonl').read_bytes().splitlines()]
 hist=json.loads((logs/'dev.json').read_bytes())
 first=json.loads(next(p.parent.glob('attempt*.jsonl')).open(encoding='utf8').readline())
 torch.manual_seed(42)
 actor=Actor(cfg,'PPO').eval()
 print(cfg.arm,'seed42 hash match',weight_hash(actor)==first['network_hashes']['actor'],first['network_hashes']['actor'][:10])
 v,c=stack_frames([FogEnv(cfg,split='dev').reset(seed=23000)[0]])
 print('init',actor(v,c).numpy())
 for r in hist:
  print(r['steps'],'zero/shuffle',[(r[k]['mean_action_delta'],r[k]['metrics']['collection']) for k in ('zero','shuffle')])
 circ=[a for a in alerts if a['kind']=='circling']
 print('episodes',len(s['episodes']),'wins',sum(t['success'] for t in s['episodes']),'maps',len(s['flights']['exposure']),'circles',len(circ),'all NE',sum(np.min(a['path_m'])>=3750 for a in circ))
 pending=s['learner']['buffer']['pending']
 if not pending:continue
 actor.load_state_dict(s['learner']['parts']['actor'])
 for lane in alerts[-1]['persistent_lanes']:
  al=next(a for a in reversed(circ) if a['lane']==lane)
  end=len(pending)-(s['steps']-al['steps'])//16
  if end<1:continue
  v,c,act,*_=map(lambda arr:torch.stack(arr)[:,lane],zip(*pending[:end]))
  mu=actor(v,c)
  d=np.abs(v[:,:2].numpy()*4000-np.array(al['path_m'])[-end-1:-1]).max()
  print(lane,al['map_seed'],al['steps'],al['span_m'],al['distance_m'],'delta',round(np.linalg.norm(np.subtract(al['path_m'][-1],al['path_m'][0])),1),'n',end,'err',d, 'phase',v[:,80:83].sum(0).numpy(),'mean',mu.mean(0).numpy(),'mu++',int((mu>0).all(1).sum()),'draw++',int((act>0).all(1).sum()),'std',actor.log_std.exp().numpy())

