from replay import *
from v22_fog.baseline_scan import ScanPolicy
name,actor,cfg,r=next(models())
out=[]
reg=MapRegistry()
for row in r['rows']:
 e=FogEnv(cfg,split='dev',registry=reg,audit=True)
 e.reset(seed=row['map_seed'])
 assert reg.manifest[e.map_seed]._asdict()==row['map_hashes']
 policy=ScanPolicy(cfg.radius_m)
 pts=[e.pos.tolist()];rew=[]
 while not e.done:
  _,reward,_,_,info=e.step(policy.act(e.pos.copy(),e.vel.copy(),e.visible()))
  pts.append(e.pos.tolist());rew.append(reward)
 out.append(dict(e.stats.finish(info),path=pts,rewards=rew))
(OUT/'scan.json').write_text(json.dumps(out),encoding='utf8')
for k in ['success','full','walls','r_train','steps','coverage']:print(k,np.mean([t[k] for t in out]),min(t[k] for t in out),max(t[k] for t in out))

