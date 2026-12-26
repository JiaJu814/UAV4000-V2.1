from pathlib import Path
import sys,json,os
import numpy as np
import torch
OUT=Path(__file__).resolve().parent
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from v22_fog.evaluate import Actor,weight_hash,FogConfig,read_file,FogEnv,stack_frames,MapRegistry
from v22_fog.observation import mlp_input
def models():
 for p in sorted((ROOT/'outputs/V22').glob('E0[345]/logs/*/dev.json')):
  folder=p.parents[2]/'checkpoints'/p.parent.name
  ident=json.loads((folder/'identity.json').read_bytes())
  cfg=FogConfig.from_json(ident['config'])
  for r in json.loads(p.read_bytes()):
   pt=read_file(folder/(str(r['steps'])+'.pt'),ident,'actor')
   actor=Actor(cfg,'PPO').eval().requires_grad_(False)
   actor.load_state_dict(pt['actor'])
   assert weight_hash(actor)==r['actor_sha256']==pt['actor_sha256']
   yield cfg.arm+str(r['steps']//1000),actor,cfg,r

@torch.inference_mode()
def replay(name,actor,cfg,r):
 rows=r['rows']
 reg=MapRegistry()
 envs=[FogEnv(cfg,split='dev',registry=reg,audit=True) for _ in rows]
 frames=[e.reset(seed=m['map_seed'])[0] for e,m in zip(envs,rows)]
 paths=np.array([m['path_m'] for m in rows])
 assert all(dict(reg.manifest[m['map_seed']]._asdict())==m['map_hashes'] for m in rows)
 records=[];probes=[]
 for t in range(600):
  v,c=stack_frames(frames)
  a=actor(v,c)
  if t%10==0:
   # Hold the other inputs fixed for each diagnostic perturbation.
   blank=actor(v,torch.zeros_like(c))
   shifted=actor(v,c.roll(1,0))
   nv=v.clone();nv[:,66:68]=0
   rev=v.clone();rev[:,66:68]*=-1
   probes.append(torch.stack([a,actor(v,c,'zero'),blank,shifted,actor(nv,c),actor(rev,c)],1).numpy())
  batch=[]
  for i,e in enumerate(envs):
   x,y=e.pos; u,w=e.vel
   frames[i],reward,term,tr,info=e.step(a[i].numpy())
   assert (term or tr)==(t==599)
   batch.append([x,y,u,w,*a[i].tolist(),*e.pos,info['hit_wall'],['explore','collect','return'].index(info['phase_start']),info['new_cells'],info['new_found'],info['dt_rx_s'],info['k_done'],info['query_completed'],reward,info['coverage_bonus'],info['discovery_bonus'],info['shaping'],info['step_energy_j'],info['terminal'],info['found_nodes'],info['collected_nodes']])
  records.append(batch)
 data=np.array(records).transpose(1,0,2)
 err=np.abs(data[:,:,6:8]-paths[:,1:]).max(axis=(1,2))
 print(name,'max deviation',err.max(),'exact',sum(err==0),'reward err',abs(data[:,:,15].sum(1)-[m['r_train'] for m in rows]).max(),flush=True)
 np.savez_compressed(OUT/(name+'.npz'),d=data,p=np.array(probes).transpose(1,0,2,3),err=err)
if __name__=='__main__':
 for args in models():replay(*args)

