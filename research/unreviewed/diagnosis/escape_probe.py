from replay import *
@torch.inference_mode()
def probe(name,actor,cfg,r):
 rows=r['rows']
 envs=[FogEnv(cfg,split='dev',registry=MapRegistry(),audit=False) for _ in rows]
 frames=[e.reset(seed=m['map_seed'])[0] for e,m in zip(envs,rows)]
 d=np.load(OUT/(name+'.npz'))['d']
 series=[]
 for t in range(600):
  if t<400:a=d[:,t,4:6]
  elif t<420:
   z=2000-np.array([e.pos for e in envs])
   a=z/np.maximum(1,np.linalg.norm(z,axis=1,keepdims=True))
  else:a=actor(*stack_frames(frames)).numpy()
  for i,e in enumerate(envs):
   frames[i],_,end,tr,info=e.step(a[i])
   if t<400: assert np.array_equal(e.pos,d[i,t,6:8])
   assert (end or tr)==(t==599)
  if t>=399:series.append([[*e.pos, e.visible().found,e.visible().completed, e.covered_cells] for e in envs])
 np.save(OUT/(name+'_return.npy'),np.array(series).transpose(1,0,2))
 print(name, 'ok',flush=True)
if __name__=='__main__':
 for args in models():probe(*args)

